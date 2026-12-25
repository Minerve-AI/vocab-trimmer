#!/usr/bin/env python3
"""
Model resizing + saving + savings estimation.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict

import torch

from .utils import log, raw_log


def is_moe(config) -> bool:
    """Check whether the model is of type Mixture-of-Experts."""
    # Try architectures first
    if hasattr(config, "architectures"):
        archs = config.architectures or [""]
        for a in archs:
            if any(k in a.lower() for k in ["moe", "mixtral"]):
                return True
    # Try model_type
    if hasattr(config, "model_type"):
        mt = config.model_type or ""
        if any(k in mt.lower() for k in ["moe", "mixtral"]):
            return True
    return False


def detect_gpu() -> dict:
    """Detect GPU availability and VRAM."""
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


def estimate_model_size(params_b: int, dtype: str = "bf16") -> float:
    """Estimate the size of a model in GB for a given dtype."""
    bytes_per_param = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}
    return params_b * bytes_per_param.get(dtype, 2) / 1024


def resize_model(model, id_map: Dict[int, int], new_vocab: int) -> None:
    """Resize the model's embeddings and LM-head."""
    log.info("=== Model resizing ===")
    t0 = time.time()
    old_vocab = model.config.vocab_size
    dtype = next(model.parameters()).dtype
    tied = getattr(model.config, "tie_word_embeddings", False)
    arch = "MoE" if is_moe(model.config) else "Dense"
    log.info(
        "Old vocab : %d -> New: %d  (%s, tied=%s)",
        old_vocab, new_vocab, arch, tied,
    )
    log.debug("Dtype: %s", dtype)
    log.debug("id_map size: %d entries", len(id_map))

    # Input embeddings
    log.debug("Starting input embeddings resize...")
    emb = model.get_input_embeddings()
    log.debug("  Old size: %s", emb.weight.shape)
    old_w = emb.weight.cpu().clone()
    log.debug("  Creating new tensor...")
    new_w = torch.nn.Parameter(torch.zeros((new_vocab, old_w.shape[1]), dtype=dtype))
    log.debug("  Copying weights (%d entries)...", len(id_map))
    for oid, nid in id_map.items():
        new_w.data[nid] = old_w[oid]
    log.debug("  Replacing the tensor in place...")
    emb.weight = new_w
    emb.num_embeddings = new_vocab
    log.info("  [OK] Input embeddings: %s -> %s", old_w.shape, new_w.shape)

    # LM-head
    lm = model.get_output_embeddings()
    if lm is not None:
        log.debug("Starting LM-head resize...")
        log.debug("  Old size: %s", lm.weight.shape)
        old_lm = lm.weight.cpu().clone()
        log.debug("  Creating new tensor...")
        new_lm = torch.nn.Parameter(
            torch.zeros((new_vocab, old_lm.shape[1]), dtype=dtype)
        )
        log.debug("  Copying weights...")
        for oid, nid in id_map.items():
            new_lm.data[nid] = old_lm[oid]
        log.debug("  Replacing the tensor in place...")
        lm.weight = new_lm
        log.info("  [OK] LM-head: %s -> %s", old_lm.shape, new_lm.shape)

    model.config.vocab_size = new_vocab
    if hasattr(model.config, "tie_word_embeddings"):
        model.config.tie_word_embeddings = False
    log.debug("Vocab size config updated: %d", new_vocab)
    log.info("Resizing finished in %.1f s", time.time() - t0)


def estimate_savings(model, old_vocab: int, new_vocab: int) -> dict:
    """Estimate size savings after trimming (with model object)."""
    h = model.config.hidden_size
    tp = sum(p.numel() for p in model.parameters())
    saved = (old_vocab - new_vocab) * h * 2 * 2  # embed + lm_head, fp16
    total = tp * 2
    return {
        "old_vocab": old_vocab,
        "new_vocab": new_vocab,
        "vocab_reduction_pct": (1 - new_vocab / old_vocab) * 100,
        "saved_mb": saved / (1024**2),
        "total_mb": total / (1024**2),
        "size_reduction_pct": saved / total * 100,
        "is_moe": is_moe(model.config),
        "total_params": tp,
    }


def estimate_savings_simple(hidden_size: int, old_vocab: int, new_vocab: int, is_moe_flag: bool) -> dict:
    """Estimate size savings after trimming (without model object)."""
    saved = (old_vocab - new_vocab) * hidden_size * 2 * 2  # embed + lm_head, fp16
    # Rough estimate of total params (embed + lm_head + rest)
    # For a dense model: ~N params, for MoE: ~N*2-3x
    total_embed_lm = (old_vocab * hidden_size * 2) * 2
    # Conservative estimate: the vocab represents ~5-15% of the total
    estimated_total = total_embed_lm * 8 if is_moe_flag else total_embed_lm * 4
    return {
        "old_vocab": old_vocab,
        "new_vocab": new_vocab,
        "vocab_reduction_pct": (1 - new_vocab / old_vocab) * 100,
        "saved_mb": saved / (1024**2),
        "total_mb": estimated_total / (1024**2),
        "size_reduction_pct": saved / estimated_total * 100,
        "is_moe": is_moe_flag,
        "total_params": estimated_total // 2,  # approx in fp16
    }


def print_savings(s: dict) -> None:
    """Print a summary of the savings."""
    log.info("=== Savings estimate ===")
    log.info(
        "Vocabulary        : %d -> %d  (%.1f%%)",
        s["old_vocab"], s["new_vocab"], s["vocab_reduction_pct"],
    )
    log.info("Saved             : %.1f MB", s["saved_mb"])
    log.info(
        "Total size        : %.1f MB (%.1f M params)",
        s["total_mb"], s["total_params"] / 1e6,
    )
    log.info("Size reduction    : %.2f%%", s["size_reduction_pct"])
    log.info("Type              : %s", "MoE" if s["is_moe"] else "Dense")
    if s["is_moe"]:
        log.info(
            "  -> For MoE models, the vocab is only a small\n"
            "    fraction of the params (embed+lm_head). The main gain\n"
            "    is in generation speed (LM-head runs per token)."
        )
    log.info("-" * 60)


def save_model_and_tokenizer(
    tok, id_map: Dict[int, int], padded_vocab: int, output_path: str, config, model_path: str = None
) -> None:
    """Save the rebuilt tokenizer and the mapping.

    The model is already saved by save_resized_embeddings().
    """
    import json
    from .tokenizer_builder import rebuild_tokenizer

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    # Save special fields from the original tokenizer_config.json
    # (not on the tokenizer object but in the file)
    orig_additional_special = []
    orig_extra_special = {}
    if model_path:
        orig_config_file = Path(model_path) / "tokenizer_config.json"
        if orig_config_file.exists():
            with open(orig_config_file) as f:
                orig_cfg = json.load(f)
            orig_additional_special = orig_cfg.get("additional_special_tokens", [])
            orig_extra_special = orig_cfg.get("extra_special_tokens", {})

    # --- Tokenizer save ---
    tok = rebuild_tokenizer(tok, id_map, len(id_map), padded_vocab=padded_vocab)

    # Recalibrate special tokens AFTER rebuilding
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id", "unk_token_id"):
        old_val = getattr(tok, attr, None)
        if old_val is not None:
            new_val = id_map.get(old_val, old_val)
            if new_val is not None and new_val < padded_vocab:
                setattr(tok, attr, new_val)
                # Root config
                if hasattr(config, attr):
                    setattr(config, attr, new_val)
                # text_config config (Qwen3.5 multimodal models)
                if hasattr(config, "text_config"):
                    old_tc = getattr(config.text_config, attr, None)
                    if old_tc is not None:
                        new_tc = id_map.get(old_tc, old_tc)
                        if new_tc is not None and new_tc < padded_vocab:
                            setattr(config.text_config, attr, new_tc)
                            log.info("  [post-rebuild] text_config.%s: %d -> %d", attr, old_tc, new_tc)
                log.info("  [post-rebuild] %s: %d -> %d", attr, old_val, new_val)

    tok.save_pretrained(str(out))

    # Manually write special IDs + special_eog_ids + original fields
    _write_special_token_ids(
        out / "tokenizer_config.json", tok,
        additional_special=orig_additional_special,
        extra_special=orig_extra_special,
        original_path=model_path,
        id_map=id_map,
    )

    # Re-write config.json with the recalibrated special tokens
    # (the initial file was written by save_resized_embeddings before recalibration)
    _write_config_special_ids(out / "config.json", config, id_map=id_map)

    log.info("[OK] Tokenizer -> %s", out)

    # --- Mapping ---
    with open(out / "id_mapping.json", "w") as f:
        json.dump(id_map, f)
    log.info("[OK] Mapping -> %s", out / "id_mapping.json")


def _write_config_special_ids(config_file: Path, config, id_map: Dict[int, int] = None) -> None:
    """Re-write config.json with the recalibrated special IDs.

    The initial file was written by save_resized_embeddings BEFORE
    recalibration. This function applies the new values to config.json
    and text_config.
    """
    import json

    if not config_file.exists():
        return

    with open(config_file, "r") as f:
        cfg = json.load(f)

    # Update the special IDs at the root
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(config, attr, None)
        if val is not None:
            cfg[attr] = val

    # Remap Qwen3.5 multimodal tokens at the config root
    multimodal_attrs = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")
    if id_map is not None:
        for attr in multimodal_attrs:
            old_val = cfg.get(attr)
            if old_val is not None:
                new_val = id_map.get(old_val, old_val)
                cfg[attr] = new_val
                log.debug("  config.json %s: %d -> %d", attr, old_val, new_val)

    # Update text_config (Qwen3.5 multimodal models)
    if "text_config" in cfg and hasattr(config, "text_config"):
        for attr in ("eos_token_id", "bos_token_id", "pad_token_id", "unk_token_id"):
            old_val = getattr(config.text_config, attr, None)
            if old_val is not None and id_map is not None:
                # Remap the value via id_map (the value in the config object
                # was not overwritten by the previous recalibration)
                new_val = id_map.get(old_val, old_val)
                cfg["text_config"][attr] = new_val
                log.debug("  config.json text_config.%s: %d -> %d", attr, old_val, new_val)
            elif old_val is not None:
                cfg["text_config"][attr] = old_val
                log.debug("  config.json text_config.%s = %d", attr, old_val)

        # Also remap multimodal tokens in text_config
        if id_map is not None:
            for attr in multimodal_attrs:
                old_val = cfg["text_config"].get(attr)
                if old_val is not None:
                    new_val = id_map.get(old_val, old_val)
                    cfg["text_config"][attr] = new_val
                    log.debug("  config.json text_config.%s: %d -> %d", attr, old_val, new_val)

    with open(config_file, "w") as f:
        json.dump(cfg, f, indent=2)
    log.debug("  config.json updated with recalibrated special IDs")


def _fix_mtp_config(config_file: Path, model) -> None:
    """Remove mtp_num_hidden_layers if the model has no MTP blocks."""
    if not config_file.exists():
        return
    with open(config_file, "r") as f:
        cfg = json.load(f)
    if cfg.get("mtp_num_hidden_layers"):
        has_mtp = any("mtp" in name for name, _ in model.named_parameters())
        if not has_mtp:
            del cfg["mtp_num_hidden_layers"]
            with open(config_file, "w") as f:
                json.dump(cfg, f, indent=2)
            log.info("  [FIX] mtp_num_hidden_layers removed (no MTP blocks)")


def _write_special_token_ids(config_file: Path, tok_or_config, additional_special=None, extra_special=None, original_path: str = None, id_map: Dict[int, int] = None) -> None:
    """Rebuild tokenizer_config.json completely after save_pretrained.

    save_pretrained() generates a minimal file that loses many fields.
    This function rebuilds the file by combining:
    - The save_pretrained() base (vocabulary, merges, etc.)
    - Fields restored from the original (added_tokens_decoder, chat_template, etc.)
    - The recalibrated special IDs
    - Removal of undesirable fields
    """
    import json

    if not config_file.exists():
        return

    # Read the original BEFORE overwriting it
    orig_cfg = {}
    if original_path:
        orig_config_file = Path(original_path) / "tokenizer_config.json"
        if orig_config_file.exists():
            with open(orig_config_file, "r", encoding="utf-8") as f:
                orig_cfg = json.load(f)

    # Read the file generated by save_pretrained()
    with open(config_file, "r", encoding="utf-8") as f:
        tconfig = json.load(f)

    # --- Remove undesirable fields added by save_pretrained() ---
    for bad_key in ("backend", "is_local", "legacy", "local_files_only", "model_specific_special_tokens"):
        tconfig.pop(bad_key, None)

    # --- Restore added_tokens_decoder from the original with remapping ---
    if "added_tokens_decoder" in orig_cfg and id_map is not None:
        new_decoder = {}
        for old_id_str, entry in orig_cfg["added_tokens_decoder"].items():
            old_id = int(old_id_str)
            new_id = id_map.get(old_id)
            if new_id is not None:
                new_decoder[str(new_id)] = entry
        tconfig["added_tokens_decoder"] = new_decoder
        log.debug("  added_tokens_decoder: %d entries (remapped)", len(new_decoder))
    elif "added_tokens_decoder" in orig_cfg:
        # No id_map: keep as-is (fallback)
        tconfig["added_tokens_decoder"] = orig_cfg["added_tokens_decoder"]
        log.debug("  added_tokens_decoder: %d entries (unmapped)", len(orig_cfg["added_tokens_decoder"]))

    # --- Restore chat_template from the original ---
    if "chat_template" in orig_cfg:
        tconfig["chat_template"] = orig_cfg["chat_template"]
        log.debug("  chat_template: restored")

    # --- Restore additional_special_tokens ---
    if additional_special:
        tconfig["additional_special_tokens"] = additional_special
        log.debug("  additional_special_tokens: %d tokens", len(additional_special))
    elif "additional_special_tokens" in orig_cfg:
        tconfig["additional_special_tokens"] = orig_cfg["additional_special_tokens"]
        log.debug("  additional_special_tokens: %d tokens (from original)", len(orig_cfg["additional_special_tokens"]))

    # --- Restore extra_special_tokens (not model_specific_special_tokens) ---
    if extra_special:
        tconfig["extra_special_tokens"] = extra_special
        log.debug("  extra_special_tokens: %d entries", len(extra_special))
    elif "extra_special_tokens" in orig_cfg:
        tconfig["extra_special_tokens"] = orig_cfg["extra_special_tokens"]
        log.debug("  extra_special_tokens: restored from original")

    # --- Restore add_bos_token from the original ---
    if "add_bos_token" in orig_cfg:
        tconfig["add_bos_token"] = orig_cfg["add_bos_token"]
        log.debug("  add_bos_token: %s", orig_cfg["add_bos_token"])

    # --- Restore special token values (eos_token, pad_token, etc.) from the original ---
    # save_pretrained() may escape to Unicode, we prefer the original values
    for tok_attr in ("eos_token", "bos_token", "pad_token", "unk_token", "additional_special_tokens"):
        if tok_attr in orig_cfg:
            tconfig[tok_attr] = orig_cfg[tok_attr]

    # --- Write the recalibrated special IDs ---
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(tok_or_config, attr, None)
        if val is not None:
            tconfig[attr] = val

    # --- Add special_eog_ids for llama.cpp ---
    eos_id = getattr(tok_or_config, "eos_token_id", None)
    if eos_id is not None:
        tconfig["special_eog_ids"] = [eos_id]
        log.info("  special_eog_ids: [%d]", eos_id)

    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(tconfig, f, indent=2)
    log.debug("  tokenizer_config.json fully rebuilt")
