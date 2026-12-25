#!/usr/bin/env python3
"""
Tokenizer reconstruction after trimming.

This module is exclusively responsible for rebuilding a functional tokenizer
with the new reduced vocabulary.
"""
from __future__ import annotations

from typing import Dict

from tokenizers import AddedToken, Tokenizer, decoders, normalizers
from tokenizers.models import BPE

from .utils import log


def rebuild_tokenizer(tok, id_map: Dict[int, int], new_vocab: int, padded_vocab: int | None = None):
    """
    Rebuild a Qwen2Tokenizer with the trimmed vocabulary.

    Steps:
      1. Filter tok._vocab (token -> id dict) according to id_map
      2. Filter tok._merges: keep only merges whose RESULT
         is in the new vocabulary
      3. Add dummy tokens to reach padded_vocab if necessary
      4. Rebuild the internal tokenizer (tokenizers.Tokenizer) with a new BPE
      5. Copy the original pre-tokenizer (llama.cpp checksum)
      6. Add the special tokens
      7. Preserve additional_special_tokens and extra_special_tokens

    Args:
        tok: Original tokenizer (Qwen2Tokenizer)
        id_map: Mapping old_id -> new_id
        new_vocab: Size of the new vocabulary
        padded_vocab: Target size with padding (optional)

    Returns:
        Rebuilt tokenizer with the new vocabulary.
    """
    if padded_vocab is None:
        padded_vocab = new_vocab

    log.info("Rebuilding tokenizer (Qwen2)...")
    old_vocab_size = len(tok)

    # 1. New vocab dict (token -> new ID) from tok._vocab
    new_vocab_dict = {t: id_map[i] for t, i in tok._vocab.items() if i in id_map}
    log.debug("  Vocab BPE: %d -> %d entries", len(tok._vocab), len(new_vocab_dict))

    # 3. Add dummy tokens to reach padded_vocab
    #    Special tokens will be added AFTER the BPE vocab, so we must
    #    reserve space: BPE_vocab + num_added = padded_vocab
    #    We use len(added_tokens_decoder) because all_special_tokens may
    #    return a subset (only tokens marked special=True)
    num_added = len(tok.added_tokens_decoder)
    bpe_target = padded_vocab - num_added
    if bpe_target > len(new_vocab_dict):
        padding_needed = bpe_target - len(new_vocab_dict)
        pad_start = len(new_vocab_dict)
        for i in range(padding_needed):
            pad_token = f"<vocab_pad_{i}>"
            new_vocab_dict[pad_token] = pad_start + i
        log.info("  Padding tokenizer: %d BPE + %d dummy -> %d BPE (+ %d specials = %d total)",
                 len(new_vocab_dict) - padding_needed, padding_needed,
                 len(new_vocab_dict), num_added, padded_vocab)

    # 2. Filter merges: result (m[0]+m[1]) must be in the new vocab
    old_merges_count = len(tok._merges)
    new_merges = [m for m in tok._merges if (m[0] + m[1]) in new_vocab_dict]
    log.debug("  Merges: %d -> %d", old_merges_count, len(new_merges))

    # 3. Build the new BPE model
    new_bpe = BPE(
        vocab=new_vocab_dict,
        merges=new_merges,
        dropout=None,
        unk_token=None,
        continuing_subword_prefix="",
        end_of_word_suffix="",
        fuse_unk=False,
        byte_fallback=False,
    )

    # 4. Build the new internal tokenizer
    new_tok_internal = Tokenizer(new_bpe)
    new_tok_internal.decoder = decoders.ByteLevel()
    new_tok_internal.normalizer = normalizers.NFC()
    # IMPORTANT: copy the original pre-tokenizer (llama.cpp checksum)
    new_tok_internal.pre_tokenizer = tok._tokenizer.pre_tokenizer

    # 5. Add all special tokens
    added_count = _add_special_tokens(new_tok_internal, tok, id_map, new_vocab_dict)
    log.debug("  Special tokens added: %d", added_count)

    # 6. Apply the new tokenizer
    tok._tokenizer = new_tok_internal
    tok._vocab = new_vocab_dict
    tok._merges = new_merges

    log.info(
        "Tokenizer reconstruit: %d -> %d tokens, %d -> %d merges, %d special",
        old_vocab_size,
        len(new_vocab_dict),
        old_merges_count,
        len(new_merges),
        added_count,
    )
    return tok


def _add_special_tokens(new_tok_internal: Tokenizer, tok, id_map: Dict[int, int], new_vocab_dict: Dict[str, int]) -> int:
    """Add the special tokens to the new internal tokenizer.

    Qwen2's special tokens are already in new_vocab_dict (BPE) with
    their remapped IDs. We also add them as added_tokens so the tokenizer
    treats them as special (special=True), BUT we must avoid re-adding them
    if they are already in the BPE vocab, because add_special_tokens would
    assign them NEW IDs beyond the BPE vocab.

    Strategy: we ALWAYS add the specials as added_tokens (required by
    Qwen2Tokenizer for special=True behavior), but we make sure the BPE vocab
    was sized so that BPE + specials = padded_vocab.
    """
    added_count = 0

    # Special tokens from the original tokenizer
    for special_tok in tok.all_special_tokens:
        new_tok_internal.add_special_tokens([AddedToken(special_tok, special=True)])
        added_count += 1

    # Important tokens (reasoning tags, roles, etc.)
    # Check they are in the new vocab or add them
    important_tokens = [
        "", "</think>",
        "<|user|>", "<|assistant|>", "<|system|>",
    ]
    for tok_str in important_tokens:
        try:
            old_id = tok.convert_tokens_to_ids(tok_str)
            if old_id not in id_map:
                # Token removed from the vocabulary -> add it as special
                new_tok_internal.add_special_tokens([AddedToken(tok_str, special=True)])
                added_count += 1
        except Exception:
            pass

    return added_count
