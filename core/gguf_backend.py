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


def _meta(reader, key: str, default: Any = None) -> Any:
    """Read a KV field via gguf-py GGUFReader.fields (compat gguf-py >= 0.10).

    gguf-py 0.19 GGUFReader exposes .fields (OrderedDict[ReaderField]) and
    get_field(); it has NO .metadata attribute. ReaderField.contents() decodes
    the value: str for string scalars, int/float for numeric scalars, and a
    python list for arrays.
    """
    field = reader.get_field(key)
    return field.contents() if field is not None else default


def _meta_all(reader) -> Dict[str, Any]:
    """Return all KV metadata as a plain dict, excluding gguf-py internals."""
    return {
        k: f.contents()
        for k, f in reader.fields.items()
        if not k.startswith("GGUF.")
    }


def _tk_prefix(reader, arch: str) -> str:
    """Return the tokenizer key prefix actually used by this GGUF.

    Some quantizers write `general.architecture`-prefixed keys
    (`qwen4exp.tokenizer.ggml.tokens`), others write bare `tokenizer.ggml.tokens`.
    Reading the wrong namespace yields empty values.
    """
    if reader.get_field(f"{arch}.tokenizer.ggml.tokens") is not None:
        return f"{arch}.tokenizer.ggml."
    if reader.get_field("tokenizer.ggml.tokens") is not None:
        return "tokenizer.ggml."
    raise ValueError("No tokenizer.ggml.tokens KV key found in GGUF")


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
    arch = _meta(reader, "general.architecture", "unknown")
    log.info("  Architecture: %s", arch)
    pfx = _tk_prefix(reader, arch)
    log.info("  Tokenizer namespace: %s", pfx)

    # Tokenizer type
    model_type = _meta(reader, f"{pfx}model", "")
    log.info("  Tokenizer model: %s", model_type)

    # Guard: only byte-level BPE
    if model_type not in ("gpt2", "bpe"):
        raise ValueError(
            f"GGUF model type '{model_type}' not supported. "
            f"Only gpt2/bpe (byte-level BPE) are accepted."
        )

    # Tokens
    tokens_field = _meta(reader, f"{pfx}tokens")
    if tokens_field is None:
        raise ValueError(f"Key {pfx}tokens missing")
    tokens: List[str] = list(tokens_field)
    n_vocab = len(tokens)
    log.info("  Vocab: %d tokens", n_vocab)

    # Token types
    token_types = list(_meta(reader, f"{pfx}token_type", [0] * n_vocab))

    # Scores
    scores = list(_meta(reader, f"{pfx}scores", [0.0] * n_vocab))

    # Merges
    merges_raw = _meta(reader, f"{pfx}merges", [])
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
        val = _meta(reader, f"{pfx}{key_suffix}")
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
        # GGUF reader.shape[0] is the fastest-varying dim (n_embd);
        # the vocab axis is shape[-1]. Match on shape[-1].
        if name_lower == "token_embd.weight" and t.shape[-1] == n_vocab:
            embed_tensor = t
        elif name_lower == "output.weight" and t.shape[-1] == n_vocab:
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
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    reader = GGUFReader(src_path)
    arch = _meta(reader, "general.architecture")
    pfx = _tk_prefix(reader, arch)

    tokens = list(_meta(reader, f"{pfx}tokens"))
    token_types = list(_meta(reader, f"{pfx}token_type", [0] * len(tokens)))
    scores = list(_meta(reader, f"{pfx}scores", [0.0] * len(tokens)))
    merges_raw = list(_meta(reader, f"{pfx}merges", []))
    specials = {
        "bos_token_id": _meta(reader, f"{pfx}bos_token_id"),
        "eos_token_id": _meta(reader, f"{pfx}eos_token_id"),
        "padding_token_id": _meta(reader, f"{pfx}padding_token_id"),
        "unknown_token_id": _meta(reader, f"{pfx}unknown_token_id"),
        "seperator_token_id": _meta(reader, f"{pfx}seperator_token_id"),
        "decoder_start_token_id": _meta(reader, f"{pfx}decoder_start_token_id"),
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
    for meta_key, meta_val in _meta_all(reader).items():
        if meta_key.endswith("_token_id") and pfx not in meta_key:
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
        f"{pfx}tokens",
        f"{pfx}token_type",
        f"{pfx}scores",
        f"{pfx}merges",
        f"{pfx}bos_token_id",
        f"{pfx}eos_token_id",
        f"{pfx}padding_token_id",
        f"{pfx}unknown_token_id",
        f"{pfx}seperator_token_id",
        f"{pfx}decoder_start_token_id",
        f"{arch}.vocab_size",
        "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
        "tokenizer.ggml.scores", "tokenizer.ggml.merges",
        "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id", "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.seperator_token_id", "tokenizer.ggml.decoder_start_token_id",
        "general.architecture",  # already set by GGUFWriter.__init__
    }

    for key, val in _meta_all(reader).items():
        if key in _skip:
            continue
        # Remap of *_token_id keys (e.g. qwen4exp.ple.eos_token_id)
        if key.endswith("_token_id") and pfx not in key:
            continue  # already written via extra_token_ids below
        if key == "general.file_type":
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
    writer.add_array(f"{pfx}tokens", new_tokens)
    writer.add_array(f"{pfx}token_type", new_types)
    writer.add_array(f"{pfx}scores", new_scores)
    writer.add_array(f"{pfx}merges", new_merges)
    writer.add_uint32(f"{arch}.vocab_size", padded_vocab)

    for key, new_id in new_specials.items():
        writer.add_uint32(f"{pfx}{key}", new_id)

    # Arch-specific token ids (e.g. qwen4exp.ple.eos_token_id), remapped
    for key, new_id in extra_token_ids.items():
        writer.add_uint32(key, new_id)

    # --- Tensors ---
    # gguf-py >= 0.19 GGUFWriter is a strict state machine: add every KV and
    # tensor-info first, then write header -> kv -> tensor-info -> tensor data.
    log.info("  Copying tensors (%d)...", len(reader.tensors))
    for tensor in reader.tensors:
        name = tensor.name
        # Row-gather only tensors whose shape[0] == original vocab_size
        # (excludes per_layer_token_embd.weight which has 10M rows for n-grams)
        is_vocab = (
            name.lower() in ("token_embd.weight", "output.weight")
            and tensor.shape[-1] == n_vocab
        )

        if is_vocab:
            data = _row_gather_tensor(reader, tensor, keep_idx, padded_vocab)
            log.info("    [prune] %s: %d rows -> %d", name, tensor.shape[-1], padded_vocab)
        else:
            bpr = _bytes_per_row(tensor)
            raw = np.frombuffer(
                reader.data[tensor.data_offset: tensor.data_offset + tensor.n_bytes],
                dtype=np.uint8,
            ).reshape(tensor.shape[-1], bpr)
            data = raw

        writer.add_tensor(
            name, data,
            raw_shape=tuple(data.shape),
            raw_dtype=GGMLQuantizationType(int(tensor.tensor_type)),
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    # write_tensors_to_file() internally emits the tensor-info section first,
    # then streams every tensor's data (see gguf-py 0.19 WriterState machine).
    writer.write_tensors_to_file()
    writer.close()
    log.info("  [OK] GGUF written: %s", dst_path)

    return {
        "old_vocab": n_vocab,
        "new_vocab": new_vocab,
        "padded_vocab": padded_vocab,
        "merges_old": len(merges_raw),
        "merges_new": len(new_merges),
    }


def _bytes_per_row(tensor) -> int:
    """Bytes occupied by ONE row of a GGUF tensor (quantized or float).

    GGML_QUANT_SIZES[type] = (block_size, bytes_per_block) where a block covers
    `block_size` elements. A row of `cols` elements has cols//block_size blocks.
    Float types are (1, itemsize) so this reduces to cols*itemsize.
    """
    from gguf.constants import GGML_QUANT_SIZES

    # n_embd is the fastest-varying dim = shape[0]; it is the axis packed
    # contiguously inside each vocab row, so a vocab row spans n_embd elements.
    n_embd = int(tensor.shape[0])
    block_size, bytes_per_block = GGML_QUANT_SIZES[int(tensor.tensor_type)]
    if n_embd % block_size != 0:
        raise ValueError(
            f"Tensor {tensor.name}: n_embd={n_embd} not divisible by "
            f"block_size={block_size}"
        )
    return (n_embd // block_size) * bytes_per_block


def _row_gather_tensor(reader, tensor, keep_idx: List[int], padded_vocab: int) -> np.ndarray:
    """
    Extract the kept rows from a tensor (works for quantized AND float types).
    Returns a uint8 buffer of shape (padded_vocab, bytes_per_row).
    """
    # The vocab axis is shape[-1]; the raw buffer packs n_embd (shape[0])
    # contiguously per vocab row, so (n_vocab, bytes_per_row) is the layout.
    n_rows = int(tensor.shape[-1])
    bpr = _bytes_per_row(tensor)

    # Slice of the raw buffer, viewed as (n_rows, bytes_per_row)
    raw = reader.data[tensor.data_offset: tensor.data_offset + tensor.n_bytes]
    tensor_data = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, bpr)

    # Gather
    keep_arr = np.array(keep_idx)
    gathered = tensor_data[keep_arr]

    # Padding (zeroed rows)
    if padded_vocab > len(keep_idx):
        pad_rows = np.zeros((padded_vocab - len(keep_idx), bpr), dtype=np.uint8)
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
    arch = _meta(reader, "general.architecture")

    tokens = list(_meta(reader, f"{arch}.tokenizer.ggml.tokens"))
    n_vocab_kv = int(_meta(reader, f"{arch}.vocab_size", 0))

    assert len(tokens) == expected_vocab, \
        f"Vocab mismatch: KV={len(tokens)}, expected={expected_vocab}"
    assert n_vocab_kv == expected_vocab, \
        f"vocab_size KV={n_vocab_kv}, expected={expected_vocab}"

    # Check that the embeddings have the right size
    for t in reader.tensors:
        if "token_embd" in t.name.lower() or t.name.lower() == "output.weight":
            assert t.shape[-1] == expected_vocab, \
                f"Tensor {t.name} shape[-1]={t.shape[-1]}, expected={expected_vocab}"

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
