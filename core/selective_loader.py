#!/usr/bin/env python3
"""
Selective loading: loads only the embeddings and the LM-head.

Allows trimming a model without loading all the weights into RAM.
The rest of the model (FFN, attention, MoE experts) is ignored during trimming.
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Any, Dict

import torch
from safetensors import safe_open
from transformers import AutoConfig

from .utils import log


def find_embedding_keys(shard_keys: list[str]) -> tuple[str, str | None]:
    """
    Find the embedding and LM-head keys in the safetensors.

    Different conventions depending on the architecture:
    - Llama/Mistral: model.embed_tokens.weight / lm_head.weight
    - Qwen: model.embed_tokens.weight / lm_head.weight
    - GPT-2: wte.weight / (shared with wte)
    - Gemma: model.embed_tokens.weight / model.norm.weight

    Returns (embed_key, lm_head_key) where lm_head_key may be None
    if the weights are shared (tie_word_embeddings).
    """
    embed_candidates = [
        "model.language_model.embed_tokens.weight",  # Qwen3.5
        "model.embed_tokens.weight",                  # Llama/Mistral/Qwen
        "transformer.wte.weight",                     # GPT-2
        "gpt_neox.embed_in.weight",                   # Neox
        "wte.weight",                                  # Legacy
        "embed_tokens.weight",                         # Fallback
    ]
    lm_head_candidates = [
        "lm_head.weight",
        "model.language_model.lm_head.weight",        # Qwen3.5
        "output.weight",
        "output_layer.weight",
        "lm_head.lm_head.weight",
        "model.head.weight",                           # MTP models
    ]

    embed_key = None
    for c in embed_candidates:
        if c in shard_keys:
            embed_key = c
            break

    lm_head_key = None
    for c in lm_head_candidates:
        if c in shard_keys:
            lm_head_key = c
            break

    if embed_key is None:
        raise ValueError(
            "Could not find the embeddings. "
            f"Available keys: {shard_keys[:10]}..."
        )

    return embed_key, lm_head_key


def load_embeddings(
    model_path: str,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """
    Load ONLY the embedding and LM-head weights.

    Returns a dict with:
    - embed_weight: tensor (vocab, hidden_size)
    - lm_head_weight: tensor (vocab, hidden_size) or None if shared
    - embed_key: key name in the safetensors
    - lm_head_key: key name in the safetensors
    - config: model config
    - tied: bool, True if the embeddings are shared
    """
    log.info("Selective loading of embeddings...")

    # 1. Load the config
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    tied = getattr(config, "tie_word_embeddings", False)

    # Get hidden_size (may be in text_config for multimodal models)
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None and hasattr(config, "text_config"):
        hidden_size = getattr(config.text_config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError("Could not find hidden_size in the config")

    log.info("  Config: hidden=%d, tied=%s", hidden_size, tied)

    # 2. Find the safetensors shards
    model_dir = Path(model_path)
    shards = sorted(glob.glob(str(model_dir / "*.safetensors")))
    if not shards:
        # Essayer model.safetensors.index.json
        index_file = model_dir / "model.safetensors.index.json"
        if index_file.exists():
            import json
            with open(index_file) as f:
                index = json.load(f)
            shard_names = set(index.get("weight_map", {}).values())
            shards = sorted(model_dir / s for s in shard_names)
        else:
            raise FileNotFoundError(f"No safetensors found in {model_dir}")

    log.info("  Shards: %d files", len(shards))

    # 3. Find the embedding keys
    all_keys = set()
    for shard in shards:
        with safe_open(shard, framework="pt") as f:
            all_keys.update(f.keys())

    embed_key, lm_head_key = find_embedding_keys(list(all_keys))
    log.info("  Embed key: %s", embed_key)
    log.info("  LM-head key: %s", lm_head_key or "(shared with embeddings)")

    # 4. Load the weights
    embed_weight = None
    lm_head_weight = None

    for shard in shards:
        with safe_open(shard, framework="pt") as f:
            if embed_key in f.keys() and embed_weight is None:
                embed_weight = f.get_tensor(embed_key).to(dtype)
                log.info("  [OK] Embeddings: %s", embed_weight.shape)

            if lm_head_key and lm_head_key in f.keys() and lm_head_weight is None:
                lm_head_weight = f.get_tensor(lm_head_key).to(dtype)
                log.info("  [OK] LM-head: %s", lm_head_weight.shape)

    if embed_weight is None:
        raise RuntimeError(f"Embeddings not found: {embed_key}")

    # If tied, the LM-head is shared with the embeddings
    if tied and lm_head_weight is None:
        lm_head_weight = embed_weight
        log.info("  [tied] LM-head shares the embedding weights")

    # Deduce vocab_size from the embedding size
    vocab_size = embed_weight.shape[0]
    # Store vocab_size in the config for the following steps
    config.vocab_size = vocab_size
    log.info("  Vocab size deduced: %d", vocab_size)

    return {
        "embed_weight": embed_weight,
        "lm_head_weight": lm_head_weight,
        "embed_key": embed_key,
        "lm_head_key": lm_head_key,
        "config": config,
        "tied": tied,
        "dtype": dtype,
        "vocab_size": vocab_size,
    }


def resize_embeddings(
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor | None,
    id_map: dict[int, int],
    padded_vocab: int,
    tied: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Resize the embeddings and the LM-head.

    Args:
        embed_weight: tensor (old_vocab, hidden_size)
        lm_head_weight: tensor (old_vocab, hidden_size) or None if tied
        id_map: mapping old_id -> new_id
        padded_vocab: new vocabulary size
        tied: True if the embeddings are shared

    Returns:
        (new_embed, new_lm_head) resized tensors
    """
    import time

    log.info("=== Embeddings resizing ===")
    t0 = time.time()
    old_vocab = embed_weight.shape[0]
    hidden_size = embed_weight.shape[1]
    dtype = embed_weight.dtype
    arch = "MoE" if any(k in str(id_map).lower() for k in ["moe"]) else "Dense"
    log.info(
        "Old vocab : %d -> New: %d  (tied=%s)",
        old_vocab, padded_vocab, tied,
    )
    log.debug("Dtype: %s, Hidden: %d", dtype, hidden_size)
    log.debug("id_map size: %d entries", len(id_map))

    # Input embeddings
    log.debug("Starting input embeddings resize...")
    log.debug("  Old size: %s", embed_weight.shape)
    new_embed = torch.zeros((padded_vocab, hidden_size), dtype=dtype)
    log.debug("  Copying weights (%d entries)...", len(id_map))

    # Vectorized mapping for performance
    old_ids = torch.tensor(list(id_map.keys()), dtype=torch.long)
    new_ids = torch.tensor(list(id_map.values()), dtype=torch.long)
    new_embed[new_ids] = embed_weight[old_ids]

    log.info("  [OK] Input embeddings: %s -> %s", embed_weight.shape, new_embed.shape)

    # LM-head
    if tied:
        # If tied, the LM-head shares the same weights
        new_lm_head = new_embed
        log.info("  [tied] LM-head shares the embedding weights")
    elif lm_head_weight is not None:
        log.debug("Starting LM-head resize...")
        log.debug("  Old size: %s", lm_head_weight.shape)
        new_lm_head = torch.zeros((padded_vocab, hidden_size), dtype=dtype)
        new_lm_head[new_ids] = lm_head_weight[old_ids]
        log.info("  [OK] LM-head: %s -> %s", lm_head_weight.shape, new_lm_head.shape)
    else:
        new_lm_head = new_embed
        log.info("  [fallback] LM-head uses the embeddings")

    log.debug("Vocab size updated: %d", padded_vocab)
    log.info("Resizing finished in %.1f s", time.time() - t0)

    return new_embed, new_lm_head


def save_resized_embeddings(
    output_path: str,
    model_path: str,
    new_embed: torch.Tensor,
    new_lm_head: torch.Tensor | None,
    config,
    id_map: dict[int, int],
    padded_vocab: int,
    embed_key: str,
    lm_head_key: str | None,
    tied: bool,
) -> None:
    """
    Save the model with the resized embeddings.

    Copies all original weights and replaces:
    - embed_tokens.weight (input embeddings)
    - lm_head.weight (LM-head)
    - config.vocab_size
    """
    import json
    from safetensors.torch import save_file

    log.info("Saving with resized embeddings...")
    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy all non-safetensors files (config, tokenizer, etc.)
    model_dir = Path(model_path)
    for f in model_dir.iterdir():
        if f.is_dir():
            continue  # Skip directories
        if f.suffix == ".safetensors":
            continue
        if f.name.endswith(".safetensors.index.json"):
            continue
        dest = out_dir / f.name
        if not dest.exists():
            _copy_file(f, dest)
            log.debug("  Copied: %s", f.name)

    # 2. Find the shards
    shards = sorted(glob.glob(str(model_dir / "*.safetensors")))
    shards = [Path(s) for s in shards]

    # 3. Copy one shard at a time, free memory between each
    import gc
    total_shards = len(shards)
    for idx, shard in enumerate(shards):
        log.debug("  Shard %d/%d: %s", idx + 1, total_shards, shard.name)
        new_tensors = {}
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                if key == embed_key:
                    new_tensors[key] = new_embed
                    log.info("  [resize] %s: %s", embed_key, new_embed.shape)
                elif key == lm_head_key and not tied:
                    new_tensors[key] = new_lm_head
                    log.info("  [resize] %s: %s", lm_head_key, new_lm_head.shape)
                else:
                    new_tensors[key] = f.get_tensor(key)

        dest = out_dir / shard.name
        save_file(new_tensors, str(dest))
        log.info("  [OK] %s", shard.name)

        # Free the memory of the processed shard
        del new_tensors
        gc.collect()

    # 4. Update config.json
    config_file = model_dir / "config.json"
    if config_file.exists():
        with open(config_file) as f:
            cfg = json.load(f)
        # Do NOT add vocab_size at the root for multimodal models
        # (only inside text_config)
        cfg["tie_word_embeddings"] = tied
        # Update text_config if present (Qwen3.5 multimodal)
        if "text_config" in cfg:
            cfg["text_config"]["vocab_size"] = padded_vocab
            log.info("  [OK] text_config.vocab_size=%d", padded_vocab)
        # Do NOT add vocab_size inside vision_config
        with open(out_dir / "config.json", "w") as f:
            json.dump(cfg, f, indent=2)
        log.info("  [OK] config.json (vocab=%d)", padded_vocab)


def _copy_file(src: Path, dst: Path) -> None:
    """Copy a file."""
    import shutil
    shutil.copy2(src, dst)
