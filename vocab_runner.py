#!/usr/bin/env python3
"""
Trimming pipeline orchestrator.

This module coordinates the pipeline steps:
  1. Loading the model and tokenizer
  2. Vocabulary analysis
  3. Mapping creation
  4. Model resize
  5. Saving

It depends on the core/ modules but contains no analysis logic.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List, Optional, Set

import torch
from transformers import AutoTokenizer

from config import VERSION
from core import (
    VocabAnalyser,
    estimate_savings_simple,
    is_moe,
    print_savings,
    save_model_and_tokenizer,
)
from core.selective_loader import load_embeddings, resize_embeddings, save_resized_embeddings
from core.trimmer import DEFAULT_KEEP, DEFAULT_REMOVE
from core.utils import detect_scripts, log, raw_log, setup_logging


def run(
    model_path: str,
    output_path: str,
    keep: Set[str] | None = None,
    remove: Set[str] | None = None,
    device: str = "auto",
    dtype: str = "auto",
    trust_remote: bool = True,
    load_4bit: bool = False,
    max_shard: str = "2GB",
    pad_to: int = 0,
    console_level: str = "INFO",
    fmt: str = "safetensors",
    engram_path: str | None = None,
    engram_output: str | None = None,
    no_id_remap: bool = False,
) -> dict:
    """
    Run the complete trimming pipeline.

    Args:
        model_path: HF repo or local path
        output_path: Output path
        keep: Scripts to keep
        remove: Scripts to remove
        device: Loading device (cpu, cuda, auto)
        dtype: Loading precision (fp16, bf16, fp32, auto)
        trust_remote: trust_remote_code
        load_4bit: Load in 4-bit (incompatible with trimming)
        max_shard: Max shard size
        pad_to: Vocabulary padding
        console_level: Console logging level

    Returns:
        Trimming report (dict).
    """
    if not log.handlers:
        setup_logging(console_level=console_level)

    log.info("=" * 60)
    log.info("Vocabulary Trimmer v%s", VERSION)
    log.debug("Python: %s", __import__("sys").version)
    log.debug("CWD: %s", Path.cwd())
    log.info("=" * 60)
    raw_log(f"Vocabulary Trimmer v{VERSION}, device={device}")

    log.info("Source      : %s", model_path)
    log.info("Output      : %s", output_path)
    log.info("Format      : %s", fmt)
    log.info("Keep        : %s", ", ".join(sorted(keep or DEFAULT_KEEP)))
    log.info("Remove      : %s", ", ".join(sorted(remove or DEFAULT_REMOVE)))

    # --- GGUF mode: dedicated pipeline ---
    if fmt == "gguf":
        return run_gguf(
            model_path=model_path,
            output_path=output_path,
            keep=keep,
            remove=remove,
            pad_to=pad_to,
            console_level=console_level,
            engram_path=engram_path,
            engram_output=engram_output,
            no_id_remap=no_id_remap,
        )

    # 0. Download
    local_path = _download_model(model_path)

    # Detect GPU
    gpu = _detect_gpu()
    if gpu["available"]:
        log.info("GPU: %s (%.0f GB VRAM)", gpu["name"], gpu["vram_gb"])
    else:
        log.info("GPU: Not detected (CPU mode)")

    # Auto device
    if device == "auto":
        device = "cpu"
        log.info(
            "Device    : cpu (auto - trimming on CPU to avoid GPU OOM)"
        )
    else:
        log.info("Device    : %s", device)
    log.info("-" * 60)

    # 1. Tokenizer
    log.info("--- 1/5: Tokenizer loading ---")
    raw_log("STEP 1: Tokenizer loading...")
    tok = AutoTokenizer.from_pretrained(
        local_path, trust_remote_code=trust_remote, legacy=False
    )
    raw_log("STEP 1: OK")
    old_vocab = len(tok)
    log.info("Tokenizer: %d tokens (%s)", old_vocab, type(tok).__name__)

    # 2. Analysis
    log.info("--- 2/5: Vocabulary analysis ---")
    raw_log("STEP 2: Vocabulary analysis...")
    ana = VocabAnalyser(tok, keep, remove, model_path=local_path)
    ana.analyse()

    # 3. Mapping + padding
    log.info("--- 3/5: ID mapping ---")
    raw_log("STEP 3: ID mapping...")
    id_map = ana.id_mapping()
    new_vocab = len(id_map)
    log.info("Mapping: %d -> %d", old_vocab, new_vocab)

    if pad_to > 0 and new_vocab % pad_to != 0:
        padded_vocab = (new_vocab // pad_to + 1) * pad_to
        log.info("--- 3b/5: Vocabulary padding ---")
        log.info(
            "  %d -> %d (multiple of %d, +%d dummy tokens)",
            new_vocab, padded_vocab, pad_to, padded_vocab - new_vocab,
        )
    else:
        padded_vocab = new_vocab

    # 4. SELECTIVE loading + resize
    log.info("--- 4/5: Selective loading & resize ---")
    raw_log(f"STEP 4: Selective loading (dtype={dtype})...")

    dt = _resolve_dtype(device, dtype)
    log.info("Dtype     : %s", dt)

    # Load ONLY the embeddings and the LM-head
    emb_data = load_embeddings(local_path, dt)
    config = emb_data["config"]
    tied = emb_data["tied"]
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None and hasattr(config, "text_config"):
        hidden_size = getattr(config.text_config, "hidden_size", None)

    raw_log("STEP 4b: resize_embeddings()...")
    # is_moe may use text_config
    cfg_check = getattr(config, "text_config", config)
    print_savings(estimate_savings_simple(hidden_size, old_vocab, new_vocab, is_moe(cfg_check)))
    new_embed, new_lm_head = resize_embeddings(
        emb_data["embed_weight"],
        emb_data["lm_head_weight"],
        id_map,
        padded_vocab,
        tied,
    )
    raw_log("resize_embeddings() done")

    # Free the old embeddings (no longer used)
    del emb_data["embed_weight"]
    del emb_data["lm_head_weight"]
    gc.collect()

    # Recalibrate special tokens
    log.info("--- Special tokens recalibration ---")
    _recalibrate_special_tokens(config, tok, id_map, padded_vocab)
    raw_log(
        f"Special tokens recalibrated: tok.eos={tok.eos_token_id}"
    )

    # Memory cleanup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    raw_log("GC + empty_cache() OK")

    # 5. Saving
    log.info("--- 5/5: Saving ---")
    raw_log("STEP 5: Saving...")
    # Store id_map in config for multimodal remapping
    config._id_map = id_map
    save_resized_embeddings(
        output_path, local_path,
        new_embed, new_lm_head,
        config, id_map, padded_vocab,
        emb_data["embed_key"], emb_data["lm_head_key"],
        tied,
    )
    save_model_and_tokenizer(tok, id_map, padded_vocab, output_path, config, local_path)

    # Report
    report = _build_report(
        model_path, output_path, config, old_vocab, new_vocab,
        padded_vocab, keep, remove, ana,
    )
    raw_log("REPORT OK")
    log.info("[OK] DONE")
    return report


# -- GGUF pipeline --


def run_gguf(
    model_path: str,
    output_path: str,
    keep: Set[str] | None = None,
    remove: Set[str] | None = None,
    pad_to: int = 0,
    console_level: str = "INFO",
    engram_path: str | None = None,
    engram_output: str | None = None,
    no_id_remap: bool = False,
) -> dict:
    """
    Direct trimming pipeline on a GGUF file.

    Args:
        model_path: path to the .gguf
        output_path: output path (.gguf)
        keep: Unicode scripts to keep
        remove: scripts to remove
        pad_to: vocabulary padding
        console_level: logging level
        no_id_remap: keep the original token IDs (no renumbering, no row
            removal). Required for models whose n-gram/PLE table is addressed
            by token ID (Qwen4 per_layer_token_embd.weight).

    Returns:
        Trimming report (dict).
    """
    from core.gguf_backend import (
        decode_gguf_tokens,
        load_gguf_vocab,
        prune_gguf,
        verify_gguf,
    )
    from core.trimmer import DEFAULT_KEEP, DEFAULT_REMOVE

    if not log.handlers:
        setup_logging(console_level=console_level)

    keep_scripts = keep or DEFAULT_KEEP
    remove_scripts = remove or DEFAULT_REMOVE

    log.info("=" * 60)
    log.info("Vocabulary Trimmer v%s [GGUF mode]", VERSION)
    log.info("=" * 60)
    # GGUF output must be a .gguf FILE; the GUI gives a folder, so append a name.
    out = Path(output_path)
    if out.is_dir() or out.suffix.lower() != ".gguf":
        out = out / (Path(model_path).stem + "-trimmed.gguf")
        output_path = str(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    log.info("Source : %s", model_path)
    log.info("Output : %s", output_path)

    # 1. Load the GGUF vocabulary
    log.info("--- 1/4: GGUF reading ---")
    gguf_data = load_gguf_vocab(model_path)
    tokens = gguf_data["tokens"]
    n_vocab = gguf_data["n_vocab"]
    model_type = gguf_data["model_type"]
    arch = gguf_data["arch"]

    # 2. Decode the tokens into Unicode text
    log.info("--- 2/4: Vocabulary analysis ---")
    texts = decode_gguf_tokens(tokens, model_type)

    # Collect the special IDs (mandatory to keep)
    special_ids: Set[int] = set()
    for key, sid in gguf_data["specials"].items():
        if sid is not None and 0 <= sid < n_vocab:
            special_ids.add(sid)

    # Also add control tokens (type CONTROL=3 in token_type)
    for i, tt in enumerate(gguf_data["token_types"]):
        if tt == 3:  # CONTROL
            special_ids.add(i)

    log.info("  Special tokens to preserve: %d", len(special_ids))

    # Classification by script
    import tqdm
    keep_ids: Set[int] = set()
    script_counts: Dict[str, int] = {}

    for tid in tqdm.tqdm(range(n_vocab), desc="GGUF analysis"):
        text = texts[tid]
        scripts = detect_scripts(text)
        for s in scripts:
            script_counts[s] = script_counts.get(s, 0) + 1

        if tid in special_ids:
            keep_ids.add(tid)
        elif scripts & keep_scripts:
            keep_ids.add(tid)
        elif not (scripts & remove_scripts):
            keep_ids.add(tid)
        # else: removed

    # Always keep the 256 byte-fallback tokens (first ASCII tokens)
    for i in range(min(256, n_vocab)):
        keep_ids.add(i)

    keep_idx = sorted(keep_ids)
    id_map = {oid: nid for nid, oid in enumerate(keep_idx)}

    log.info("  Keep   : %d", len(keep_idx))
    log.info("  Remove : %d", n_vocab - len(keep_idx))
    log.info("  Reduction: %.1f%%", (1 - len(keep_idx) / n_vocab) * 100)

    # 3. GGUF prune
    log.info("--- 3/4: GGUF rewriting ---")
    report = prune_gguf(
        src_path=model_path,
        dst_path=output_path,
        keep_idx=keep_idx,
        id_map=id_map,
        pad_to=pad_to,
        no_remap=no_id_remap,
    )

    # 4. Verification
    # A split output is written as `stem-00001-of-0000N.gguf`, so verification
    # must target the shard #1 name returned by the writer, not dst_path.
    out_shards = report.get("output_shards") or [output_path]
    output_path = out_shards[0]
    log.info("--- 4/5: Verification ---")
    verify_gguf(output_path, report["padded_vocab"])

    # 5. Engram part (optional): reuse the SAME id_map so IDs stay identical
    engram_report = None
    if engram_path:
        log.info("--- 5/5: Engram part (same id_map) ---")
        engram_data = load_gguf_vocab(engram_path)
        # Guarantee identical vocabulary before applying the shared mapping
        if engram_data["n_vocab"] != n_vocab:
            raise ValueError(
                f"Engram vocab ({engram_data['n_vocab']}) != model vocab "
                f"({n_vocab}): the two parts must share the same tokenizer."
            )
        if engram_data["tokens"] != tokens:
            raise ValueError(
                "Engram token list differs from the model token list: "
                "cannot guarantee identical IDs. Aborting."
            )
        if engram_output is None:
            engram_output = str(Path(output_path).with_name(
                Path(output_path).stem + "_engram.gguf"
            ))
        engram_report = prune_gguf(
            src_path=engram_path,
            dst_path=engram_output,
            keep_idx=keep_idx,
            id_map=id_map,
            pad_to=pad_to,
            no_remap=no_id_remap,
        )
        engram_output = (engram_report.get("output_shards") or [engram_output])[0]
        verify_gguf(engram_output, engram_report["padded_vocab"])
        log.info("[OK] Engram -> %s (ids identical to model)", engram_output)

    # Final report
    full_report = {
        "version": VERSION,
        "model": model_path,
        "output": output_path,
        "format": "gguf",
        "architecture": arch,
        "old_vocab": n_vocab,
        "new_vocab": report["new_vocab"],
        "padded_vocab": report["padded_vocab"],
        "keep_scripts": sorted(keep_scripts),
        "remove_scripts": sorted(remove_scripts),
        "script_counts": script_counts,
        "merges_old": report["merges_old"],
        "merges_new": report["merges_new"],
        "mode": report.get("mode", "remap"),
        "ids_remapped": not no_id_remap,
        "shard_count": report.get("shard_count", 1),
        "output_shards": report.get("output_shards", [output_path]),
    }
    if engram_path:
        full_report["engram"] = {
            "source": engram_path,
            "output": engram_output,
            "new_vocab": engram_report["new_vocab"],
            "padded_vocab": engram_report["padded_vocab"],
            "ids_identical_to_model": True,
        }

    out = Path(output_path)
    report_path = out.parent / "report.json"
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2)
    log.info("[OK] Report -> %s", report_path)
    log.info("[OK] DONE (GGUF mode)")
    return full_report


# -- Private functions --


def _download_model(model_path: str) -> str:
    """
    Download the model from HF, only if necessary.

    Checks whether the model is already downloaded by comparing the list of
    remote files with the local files. If all files are present and have the
    right size, the download is skipped.
    """
    if Path(model_path).exists():
        log.info("Local model detected: %s", model_path)
        return model_path

    from huggingface_hub import HfApi, snapshot_download
    from app_config import resolve_models_path

    safe_name = model_path.replace("/", "_")
    models_base = Path(resolve_models_path())
    cache_dir = models_base / safe_name / "original"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Get the list of remote files
    log.info("--- 0/5: Model verification ---")
    log.info("  Repo  : %s", model_path)
    log.info("  Cache : %s", cache_dir)

    try:
        api = HfApi()
        remote_files_set = set(api.list_repo_files(repo_id=model_path, repo_type="model"))
        log.info("  Remote files: %d", len(remote_files_set))
    except Exception as e:
        log.warning("  Cannot verify online: %s", e)
        log.info("  Full download...")
        snapshot_download(
            repo_id=model_path,
            local_dir=str(cache_dir),
        )
        log.info("[OK] Downloaded to %s", cache_dir)
        return str(cache_dir)

    # Compare with the local files
    local_files = {f.name for f in cache_dir.rglob("*") if f.is_file()}
    missing = remote_files_set - local_files

    if not missing:
        log.info("  [OK] Model already complete (%d files), download skipped", len(remote_files_set))
        return str(cache_dir)

    log.info("  Missing files: %d / %d", len(missing), len(remote_files_set))
    log.info("  Incremental download...")

    # Download only the missing files
    snapshot_download(
        repo_id=model_path,
        local_dir=str(cache_dir),
    )
    log.info("[OK] Downloaded to %s", cache_dir)
    return str(cache_dir)


def _detect_gpu() -> dict:
    """Detect GPU availability."""
    if not torch.cuda.is_available():
        return {"available": False, "name": "CPU", "vram_gb": 0}
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": name,
        "vram_gb": props.total_memory / (1024**3),
        "count": torch.cuda.device_count(),
    }


def _resolve_dtype(device: str, dtype: str) -> torch.dtype:
    """Resolve the dtype to use."""
    if dtype == "auto":
        return torch.bfloat16 if device == "cuda" else torch.float32
    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }.get(dtype, torch.float32)


def _recalibrate_special_tokens(config, tok, id_map, padded_vocab):
    """Recalibrate special token IDs."""
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id", "unk_token_id"):
        # Tokenizer
        old_val = getattr(tok, attr, None)
        if old_val is not None:
            new_val = id_map.get(old_val, old_val)
            if new_val is not None and new_val < padded_vocab:
                setattr(tok, attr, new_val)
                log.info("  [tok] %s: %d -> %d", attr, old_val, new_val)
            else:
                log.warning(
                    "  [tok] %s: %d -> NOT FOUND in id_map",
                    attr, old_val,
                )
        # Config (optional, some configs don't have these attributes)
        old_cfg = getattr(config, attr, None)
        if old_cfg is not None:
            new_val = id_map.get(old_cfg, old_cfg)
            if new_val is not None and new_val < padded_vocab:
                setattr(config, attr, new_val)
                log.info("  [cfg] %s: %d -> %d", attr, old_cfg, new_val)

    # Also remap Qwen3.5 multimodal tokens (image, video, vision)
    multimodal_attrs = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")
    for attr in multimodal_attrs:
        old_val = getattr(config, attr, None)
        if old_val is not None:
            new_val = id_map.get(old_val, old_val)
            if new_val is not None and new_val < padded_vocab:
                setattr(config, attr, new_val)
                log.info("  [cfg] %s: %d -> %d", attr, old_val, new_val)
        # text_config
        if hasattr(config, "text_config"):
            old_tc = getattr(config.text_config, attr, None)
            if old_tc is not None:
                new_tc = id_map.get(old_tc, old_tc)
                if new_tc is not None and new_tc < padded_vocab:
                    setattr(config.text_config, attr, new_tc)
                    log.info("  [cfg] text_config.%s: %d -> %d", attr, old_tc, new_tc)


def _build_report(
    model_path, output_path, config, old_vocab, new_vocab,
    padded_vocab, keep, remove, ana,
) -> dict:
    """Build the trimming report."""
    # Get hidden_size
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None and hasattr(config, "text_config"):
        hidden_size = getattr(config.text_config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = 0

    report = {
        "version": VERSION,
        "model": model_path,
        "output": output_path,
        "old_vocab": old_vocab,
        "new_vocab": new_vocab,
        "padded_vocab": padded_vocab,
        "keep_scripts": sorted(keep or DEFAULT_KEEP),
        "remove_scripts": sorted(remove or DEFAULT_REMOVE),
        "script_counts": ana.script_counts,
        "savings": estimate_savings_simple(hidden_size, old_vocab, new_vocab, is_moe(getattr(config, "text_config", config))),
    }
    out = Path(output_path)
    with open(out / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    log.info("[OK] Report -> %s", out / "report.json")
    return report


# -- CLI --
def cli():
    p = argparse.ArgumentParser(description=f"Vocabulary Trimmer v{VERSION}")
    p.add_argument("--model", default=None, help="HF repo or local path")
    p.add_argument("--output", default=None, help="Output path")
    p.add_argument(
        "--keep", nargs="+", default=["Latin", "Greek"], help="Scripts to keep"
    )
    p.add_argument("--remove", nargs="+", default=None, help="Scripts to remove")
    p.add_argument("--device", default="auto", help="Device (cpu, cuda, auto)")
    p.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "fp16", "bf16", "fp32"],
    )
    p.add_argument(
        "--4bit",
        dest="load_4bit",
        action="store_true",
        help="Load model in 4-bit (bitsandbytes)",
    )
    p.add_argument(
        "--pad-to",
        type=int,
        default=0,
        choices=[0, 8, 16, 32, 64, 128, 256],
        help="Pad vocab to nearest multiple of N (ex: 64)",
    )
    p.add_argument(
        "--no-trust", action="store_true", help="Disable trust_remote_code"
    )
    p.add_argument(
        "--console-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console logging level",
    )
    p.add_argument(
        "--format",
        default="safetensors",
        choices=["safetensors", "gguf"],
        help="Input format (safetensors|gguf)",
    )
    p.add_argument(
        "--engram", default=None,
        help="Engram/n-gram GGUF part to trim with the SAME id_map (GGUF mode)",
    )
    p.add_argument(
        "--engram-output", default=None,
        help="Output path for the trimmed engram part (default: <output>_engram.gguf)",
    )
    p.add_argument(
        "--no-id-remap",
        action="store_true",
        help="Keep the original token IDs: no renumbering, no tensor row removal. "
             "Removed tokens are flagged token_type=CONTROL and merges are "
             "filtered. Required for models whose n-gram/PLE table is indexed by "
             "token ID (Qwen4 per_layer_token_embd.weight).",
    )
    p.add_argument("--gui", action="store_true", help="Launch the GUI interface")
    args = p.parse_args()

    if args.gui:
        from vocab_gui import launch_gui
        launch_gui()
        return

    run(
        model_path=args.model,
        output_path=args.output,
        keep=set(args.keep),
        remove=set(args.remove) if args.remove else DEFAULT_REMOVE,
        device=args.device,
        dtype=args.dtype,
        trust_remote=not args.no_trust,
        load_4bit=args.load_4bit,
        pad_to=args.pad_to,
        no_id_remap=args.no_id_remap,
        console_level=args.console_level,
        fmt=args.format,
        engram_path=args.engram,
        engram_output=args.engram_output,
    )


if __name__ == "__main__":
    cli()
