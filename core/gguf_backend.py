#!/usr/bin/env python3
"""
GGUF backend: direct reading, analysis, pruning and writing of a .gguf file.

This module lets Vocab Trimmer work directly on a GGUF file
(without going through safetensors). It is inspired by the approach of
ASCII-Condensed-prune-tools (binary row-gather, gguf.GGUFReader/Writer).

Main functions:
  - load_gguf_vocab(path): extract tokens, types, merges, scores, specials, arch
  - prune_gguf(src, dst, keep_idx, id_map, ...): rewrite the full GGUF
  - verify_gguf(path, expected_n): post-prune structural verification
"""
from __future__ import annotations

import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from .utils import log

# ---------------------------------------------------------------------------
# GPT-2 byte-to-unicode map (needed to decode byte-level GGUF tokens)
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> Dict[int, str]:
    """
    Copy of OpenAI's GPT-2 bytes_to_unicode() map.
    Used to encode bytes -> unicode (the format stored in GGUF).
    """
    bs = list(range(ord("!"), ord("~") + 1)) + \
         list(range(ord("\xa1"), ord("\xac") + 1)) + \
         list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_MAP = _bytes_to_unicode()
_INV_BYTE_MAP = {v: k for k, v in _BYTE_MAP.items()}


def gguf_token_to_text(raw_token: str) -> str:
    """
    Decode a token stored in GPT-2 byte-level format (used by GGUF BPE).
    Each unicode character in the GGUF corresponds to one original byte.
    """
    raw_bytes = bytes(_INV_BYTE_MAP.get(ch, ord(ch)) for ch in raw_token)
    return raw_bytes.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# GGUF reading
# ---------------------------------------------------------------------------

# KV keys to SKIP during copying (rewritten by the prune)
_SKIP_KEYS = {
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.seperator_token_id",
    "tokenizer.ggml.decoder_start_token_id",
    f"general.architecture",
}


def load_gguf_vocab(path: str) -> Dict[str, Any]:
    """
    Extract the vocabulary and metadata from a GGUF file.

    Returns:
        dict with: tokens (list[str]), token_types, scores, merges,
                   specials (dict), arch (str), model_type (str),
                   n_vocab (int), tensors (list), file_path
    """
    from gguf import GGUFReader, GGUFValueType

    log.info("Opening GGUF: %s", path)
    reader = GGUFReader(path)

    # Architecture
    arch = reader.metadata.get("general.architecture", "unknown")
    log.info("  Architecture: %s", arch)

    # Tokenizer type
    model_type = reader.metadata.get(f"{arch}.tokenizer.ggml.model", "")
    log.info("  Tokenizer model: %s", model_type)

    # Guard: only byte-level BPE
    if model_type not in ("gpt2", "bpe"):
        raise ValueError(
            f"GGUF model type '{model_type}' not supported. "
            f"Only gpt2/bpe (byte-level BPE) are accepted."
        )

    # Tokens
    tokens_field = reader.metadata.get(f"{arch}.tokenizer.ggml.tokens")
    if tokens_field is None:
        raise ValueError(f"Key {arch}.tokenizer.ggml.tokens missing")
    tokens: List[str] = list(tokens_field)
    n_vocab = len(tokens)
    log.info("  Vocab: %d tokens", n_vocab)

    # Token types
    token_types = list(reader.metadata.get(f"{arch}.tokenizer.ggml.token_type", [0] * n_vocab))

    # Scores
    scores = list(reader.metadata.get(f"{arch}.tokenizer.ggml.scores", [0.0] * n_vocab))

    # Merges
    merges_raw = reader.metadata.get(f"{arch}.tokenizer.ggml.merges", [])
    merges: List[Tuple[str, str]] = []
    for m in merges_raw:
        parts = m.split(" ", 1)
        if len(parts) == 2:
            merges.append((parts[0], parts[1]))
    log.info("  Merges: %d", len(merges))

    # Special token IDs
    specials: Dict[str, int] = {}
    for key_suffix in ("bos_token_id", "eos_token_id", "padding_token_id",
                       "unknown_token_id", "seperator_token_id",
                       "decoder_start_token_id"):
        val = reader.metadata.get(f"{arch}.tokenizer.ggml.{key_suffix}")
        if val is not None:
            specials[key_suffix] = int(val)

    # Tensors
    tensors = list(reader.tensors)
    log.info("  Tensors: %d", len(tensors))

    # Identify the vocab tensors (embeddings + output)
    # Warning: do NOT match per_layer_token_embd (n-gram, shape[0] != vocab_size)
    embed_tensor = None
    output_tensor = None
    for t in tensors:
        name_lower = t.name.lower()
        if name_lower == "token_embd.weight" and t.shape[0] == n_vocab:
            embed_tensor = t
        elif name_lower == "output.weight" and t.shape[0] == n_vocab:
            output_tensor = t

    return {
        "tokens": tokens,
        "token_types": token_types,
        "scores": scores,
        "merges": merges,
        "specials": specials,
        "arch": arch,
        "model_type": model_type,
        "n_vocab": n_vocab,
        "tensors": tensors,
        "reader": reader,
        "embed_tensor": embed_tensor,
        "output_tensor": output_tensor,
        "path": path,
    }


# ---------------------------------------------------------------------------
# GGUF prune (rewrite)
# ---------------------------------------------------------------------------

def prune_gguf(
    src_path: str,
    dst_path: str,
    keep_idx: List[int],
    id_map: Dict[int, int],
    *,
    pad_to: int = 0,
) -> Dict[str, Any]:
    """
    Rewrite a GGUF file with the trimmed vocabulary.

    Args:
        src_path: path of the source .gguf
        dst_path: path of the output .gguf
        keep_idx: sorted list of old indices to keep
        id_map: mapping old_id -> new_id
        pad_to: padding (0 = no padding)

    Returns:
        report dict {old_vocab, new_vocab, padded_vocab, merges_kept, ...}
    """
    from gguf import GGUFWriter, GGUFReader, GGUFValueType
    from gguf.constants import GGML_QUANT_SIZES, GGUF_TYPE_STRING, GGUF_TYPE_UINT32

    reader = GGUFReader(src_path)
    arch = reader.metadata["general.architecture"]

    tokens = list(reader.metadata[f"{arch}.tokenizer.ggml.tokens"])
    token_types = list(reader.metadata.get(f"{arch}.tokenizer.ggml.token_type", [0] * len(tokens)))
    scores = list(reader.metadata.get(f"{arch}.tokenizer.ggml.scores", [0.0] * len(tokens)))
    merges_raw = list(reader.metadata.get(f"{arch}.tokenizer.ggml.merges", []))
    specials = {
        "bos_token_id": reader.metadata.get(f"{arch}.tokenizer.ggml.bos_token_id"),
        "eos_token_id": reader.metadata.get(f"{arch}.tokenizer.ggml.eos_token_id"),
        "padding_token_id": reader.metadata.get(f"{arch}.tokenizer.ggml.padding_token_id"),
        "unknown_token_id": reader.metadata.get(f"{arch}.tokenizer.ggml.unknown_token_id"),
        "seperator_token_id": reader.metadata.get(f"{arch}.tokenizer.ggml.seperator_token_id"),
        "decoder_start_token_id": reader.metadata.get(f"{arch}.tokenizer.ggml.decoder_start_token_id"),
    }

    n_vocab = len(tokens)
    new_tokens = [tokens[i] for i in keep_idx]
    new_types = [token_types[i] for i in keep_idx]
    new_scores = [scores[i] for i in keep_idx]

    # Padding
    new_vocab = len(keep_idx)
    padded_vocab = new_vocab
    if pad_to > 0 and new_vocab % pad_to != 0:
        padded_vocab = (new_vocab // pad_to + 1) * pad_to
        pad_count = padded_vocab - new_vocab
        for i in range(pad_count):
            new_tokens.append(f"<pad_{i}>")
            new_types.append(1)  # NORMAL
            new_scores.append(0.0)
        log.info("  Padding: %d -> %d (+%d dummy)", new_vocab, padded_vocab, pad_count)

    # Merge filtering (strict rule: L, R, L+R all kept)
    keep_set = set(keep_idx)
    new_token_set = set(new_tokens)
    new_merges: List[str] = []
    for m_str in merges_raw:
        parts = m_str.split(" ", 1)
        if len(parts) != 2:
            continue
        left, right = parts
        merged = left + right
        if left in new_token_set and right in new_token_set and merged in new_token_set:
            new_merges.append(m_str)
    log.info("  Merges: %d -> %d", len(merges_raw), len(new_merges))

    # Remap special token IDs (tokenizer.ggml.* + arch-specific *.ple.*_token_id)
    new_specials: Dict[str, int] = {}
    for key, old_id in specials.items():
        if old_id is not None:
            new_id = id_map.get(int(old_id))
            if new_id is not None:
                new_specials[key] = new_id
            else:
                log.warning("  Special %s (id=%d) not mapped -> removed", key, old_id)

    # Remap of arch-specific *_token_id keys (e.g. qwen4exp.ple.eos_token_id)
    extra_token_ids: Dict[str, int] = {}
    for meta_key, meta_val in reader.metadata.items():
        if meta_key.endswith("_token_id") and f"{arch}.tokenizer.ggml." not in meta_key:
            old_id = int(meta_val)
            new_id = id_map.get(old_id)
            if new_id is not None:
                extra_token_ids[meta_key] = new_id
            else:
                log.warning("  %s (id=%d) not mapped -> kept at 0", meta_key, old_id)
                extra_token_ids[meta_key] = 0

    # --- Writing ---
    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(dst_path, arch)

    # Header / metadata KV
    _skip = {
        f"{arch}.tokenizer.ggml.tokens",
        f"{arch}.tokenizer.ggml.token_type",
        f"{arch}.tokenizer.ggml.scores",
        f"{arch}.tokenizer.ggml.merges",
        f"{arch}.tokenizer.ggml.bos_token_id",
        f"{arch}.tokenizer.ggml.eos_token_id",
        f"{arch}.tokenizer.ggml.padding_token_id",
        f"{arch}.tokenizer.ggml.unknown_token_id",
        f"{arch}.tokenizer.ggml.seperator_token_id",
        f"{arch}.tokenizer.ggml.decoder_start_token_id",
        f"{arch}.vocab_size",
    }

    for key, val in reader.metadata.items():
        if key in _skip:
            continue
        # Remap of *_token_id keys (e.g. qwen4exp.ple.eos_token_id)
        if key.endswith("_token_id") and f"{arch}.tokenizer.ggml." not in key:
            continue  # already written via extra_token_ids below
        if key == "general.architecture":
            writer.add_string(key, val)
        elif key == "general.file_type":
            writer.add_uint32(key, int(val))
        elif key in extra_token_ids:
            writer.add_uint32(key, extra_token_ids[key])
        elif isinstance(val, str):
            writer.add_string(key, val)
        elif isinstance(val, bool):
            writer.add_bool(key, val)
        elif isinstance(val, (int, np.integer)):
            writer.add_uint32(key, int(val))
        elif isinstance(val, (float, np.floating)):
            writer.add_float32(key, float(val))
        elif isinstance(val, list):
            if len(val) == 0:
                continue
            sample = val[0]
            if isinstance(sample, str):
                writer.add_array(key, list(val))
            elif isinstance(sample, (np.uint32, np.int32, int)):
                writer.add_array(key, [int(x) for x in val])
            elif isinstance(sample, (np.float32, float)):
                writer.add_array(key, [float(x) for x in val])
            else:
                writer.add_array(key, list(val))

    # Rewrite the modified tokenizer keys
    writer.add_array(f"{arch}.tokenizer.ggml.tokens", new_tokens)
    writer.add_array(f"{arch}.tokenizer.ggml.token_type", new_types)
    writer.add_array(f"{arch}.tokenizer.ggml.scores", new_scores)
    writer.add_array(f"{arch}.tokenizer.ggml.merges", new_merges)
    writer.add_uint32(f"{arch}.vocab_size", padded_vocab)

    for key, new_id in new_specials.items():
        writer.add_uint32(f"{arch}.tokenizer.ggml.{key}", new_id)

    # --- Tensors ---
    log.info("  Copying tensors (%d)...", len(reader.tensors))
    for tensor in reader.tensors:
        name = tensor.name
        # Row-gather only tensors whose shape[0] == original vocab_size
        # (excludes per_layer_token_embd.weight which has 10M rows for n-grams)
        is_vocab = (
            name.lower() in ("token_embd.weight", "output.weight")
            and tensor.shape[0] == n_vocab
        )

        if is_vocab:
            # Row-gather
            new_tensor = _row_gather_tensor(reader, tensor, keep_idx, padded_vocab)
            writer.add_tensor(name, new_tensor)
            log.info("    [prune] %s: %d rows -> %d", name, tensor.shape[0], padded_vocab)
        else:
            # Passthrough
            raw = reader.data[tensor.data_offset: tensor.data_offset + tensor.n_bytes]
            writer.add_tensor_raw_data(name, tensor.tensor_type, tensor.shape, raw)

    writer.close()
    log.info("  [OK] GGUF written: %s", dst_path)

    return {
        "old_vocab": n_vocab,
        "new_vocab": new_vocab,
        "padded_vocab": padded_vocab,
        "merges_old": len(merges_raw),
        "merges_new": len(new_merges),
    }


def _row_gather_tensor(reader, tensor, keep_idx: List[int], padded_vocab: int) -> np.ndarray:
    """
    Extract the kept rows from a tensor (works for quantized AND float types).
    """
    from gguf.constants import GGML_QUANT_SIZES

    tensor_type = tensor.tensor_type
    shape = tensor.shape  # numpy shape
    n_rows = shape[0]

    # Slice of the raw buffer
    raw = reader.data[tensor.data_offset: tensor.data_offset + tensor.n_bytes]

    # Compute the size of one row in bytes
    if tensor_type in GGML_QUANT_SIZES:
        block_size, row_bytes = GGML_QUANT_SIZES[tensor_type]
    else:
        # Float types: F32, F16, BF16
        dtype_map = {
            0: np.float32,   # GGML_TYPE_F32
            1: np.float16,   # GGML_TYPE_F16
            16: np.float32,  # GGML_TYPE_BF16 (stored as f32 on some impls)
        }
        np_dtype = dtype_map.get(tensor_type, np.float32)
        row_bytes = (shape[1] * np.dtype(np_dtype).itemsize)
        block_size = 1

    # Reshape to (n_rows, row_bytes)
    tensor_data = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, row_bytes)

    # Gather
    keep_arr = np.array(keep_idx)
    gathered = tensor_data[keep_arr]

    # Padding (zeros)
    if padded_vocab > len(keep_idx):
        pad_rows = np.zeros((padded_vocab - len(keep_idx), row_bytes), dtype=np.uint8)
        gathered = np.concatenate([gathered, pad_rows], axis=0)

    return gathered


# ---------------------------------------------------------------------------
# Post-prune verification
# ---------------------------------------------------------------------------

def verify_gguf(path: str, expected_vocab: int) -> bool:
    """
    Verify the structure of a pruned GGUF.
    Returns True if everything is OK, raises an exception otherwise.
    """
    from gguf import GGUFReader

    reader = GGUFReader(path)
    arch = reader.metadata["general.architecture"]

    tokens = list(reader.metadata[f"{arch}.tokenizer.ggml.tokens"])
    n_vocab_kv = int(reader.metadata.get(f"{arch}.vocab_size", 0))

    assert len(tokens) == expected_vocab, \
        f"Vocab mismatch: KV={len(tokens)}, expected={expected_vocab}"
    assert n_vocab_kv == expected_vocab, \
        f"vocab_size KV={n_vocab_kv}, expected={expected_vocab}"

    # Check that the embeddings have the right size
    for t in reader.tensors:
        if "token_embd" in t.name.lower() or t.name.lower() == "output.weight":
            assert t.shape[0] == expected_vocab, \
                f"Tensor {t.name} shape[0]={t.shape[0]}, expected={expected_vocab}"

    log.info("  [OK] Verification GGUF: vocab=%d, tensors OK", expected_vocab)
    return True


# ---------------------------------------------------------------------------
# GGUF token -> Unicode string conversion for analysis by VocabAnalyser
# ---------------------------------------------------------------------------

def decode_gguf_tokens(tokens: List[str], model_type: str) -> List[str]:
    """
    Decode GGUF tokens into Unicode text.
    For gpt2/bpe (byte-level), each token is encoded via bytes_to_unicode.
    """
    if model_type in ("gpt2", "bpe"):
        return [gguf_token_to_text(t) for t in tokens]
    return tokens
