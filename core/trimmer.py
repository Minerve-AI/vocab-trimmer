#!/usr/bin/env python3
"""
Vocabulary analysis and old_id -> new_id mapping computation.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Dict, Set

import tqdm
from transformers import AutoTokenizer

from .tokenizer_config import (
    TokenizerConfigResult,
    parse_model_config,
    parse_tokenizer_config,
)
from .utils import SCRIPT_LABELS, detect_scripts, log, raw_log


DEFAULT_KEEP: Set[str] = {"Latin", "Greek", "Emoji", "Unknown"}
DEFAULT_REMOVE: Set[str] = set(SCRIPT_LABELS.keys()) - DEFAULT_KEEP


class VocabAnalyser:
    """Analyze a tokenizer's vocabulary and compute the trimming mapping."""

    def __init__(
        self,
        tokenizer,
        keep_scripts: Set[str] | None = None,
        remove_scripts: Set[str] | None = None,
        model_path: str | None = None,
    ):
        self.tokenizer = tokenizer
        self.keep_scripts = keep_scripts or DEFAULT_KEEP
        self.remove_scripts = remove_scripts or DEFAULT_REMOVE
        self.vocab_size = len(tokenizer)
        self.script_counts: Dict[str, int] = {}
        self.remove_ids: Set[int] = set()
        self.keep_ids: Set[int] = set()
        self.mixed_count: int = 0  # tokens with >=2 scripts

        # --- Collect ALL special token IDs ---
        self.special_ids = self._collect_special_ids(tokenizer, model_path)

    @staticmethod
    def _collect_special_ids(tokenizer, model_path: str | None) -> Set[int]:
        """
        Collect all special token IDs from:
          1. The tokenizer (all_special_ids, standard attributes, etc.)
          2. tokenizer_config.json (IDs + resolved strings)
          3. config.json (explicit IDs)
        """
        special_ids: Set[int] = set()
        vocab_size = len(tokenizer)

        # --- 1. Tokenizer interne ---
        # all_special_ids
        for tid in tokenizer.all_special_ids:
            if 0 <= tid < vocab_size:
                special_ids.add(tid)

        # Standard attributes
        for attr in ("eos_token_id", "bos_token_id", "pad_token_id", "unk_token_id"):
            val = getattr(tokenizer, attr, None)
            if val is not None:
                if isinstance(val, list):
                    special_ids.update(v for v in val if 0 <= v < vocab_size)
                elif isinstance(val, int) and 0 <= val < vocab_size:
                    special_ids.add(val)

        # all_special_tokens (inclut additional_special_tokens + tokens standards)
        # IMPORTANT: Also keep the BPE subtokens of each special string
        # to avoid the duplication bug (e.g. "assistantassistant")
        for tok_str in tokenizer.all_special_tokens:
            try:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if tid is not None and 0 <= tid < vocab_size:
                    special_ids.add(tid)
                # Keep the BPE subtokens that make up this special token
                VocabAnalyser._collect_bpe_subtokens(tokenizer, tok_str, special_ids, vocab_size)
            except Exception:
                pass

        # added_tokens_encoder
        if hasattr(tokenizer, "added_tokens_encoder"):
            for _tok_str, tid in tokenizer.added_tokens_encoder.items():
                if 0 <= tid < vocab_size:
                    special_ids.add(tid)

        # --- 2. Config files ---
        config_result = VocabAnalyser._load_config_results(model_path, tokenizer)
        special_ids.update(tid for tid in config_result.ids if 0 <= tid < vocab_size)

        # Resolve the strings
        resolved, unresolved = VocabAnalyser._resolve_strings(
            tokenizer, config_result.strings_to_resolve
        )
        special_ids.update(resolved)

        if unresolved:
            log.warning("Unresolved strings: %s", unresolved)

        return special_ids

    @staticmethod
    def _load_config_results(
        model_path: str | None, tokenizer
    ) -> TokenizerConfigResult:
        """Load results from tokenizer_config.json and config.json."""
        result = TokenizerConfigResult()

        model_dir = Path(model_path) if model_path else None

        # Try the direct path
        if model_dir and model_dir.is_dir():
            result.merge(parse_tokenizer_config(model_dir))
            result.merge(parse_model_config(model_dir))
            return result

        # Fallback: load from HF
        if tokenizer.name_or_path:
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    tok_dir = AutoTokenizer.from_pretrained(
                        tokenizer.name_or_path
                    )
                    tok_dir.save_pretrained(tmpdir)
                    result.merge(parse_tokenizer_config(Path(tmpdir)))
                    result.merge(parse_model_config(Path(tmpdir)))
            except Exception as e:
                log.warning("HF config loading failed: %s", e)

        return result

    @staticmethod
    def _resolve_strings(tokenizer, strings: list[str]) -> tuple[Set[int], list[str]]:
        """Resolve a list of strings to IDs via the tokenizer."""
        resolved: Set[int] = set()
        unresolved: list[str] = []
        vocab_size = len(tokenizer)

        for tok_str in strings:
            try:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if tid is not None and 0 <= tid < vocab_size:
                    resolved.add(tid)
                    log.debug("  Resolved: %r -> ID %d", tok_str, tid)
                else:
                    unresolved.append(tok_str)
            except Exception:
                unresolved.append(tok_str)

        return resolved, unresolved

    @staticmethod
    def _collect_bpe_subtokens(tokenizer, tok_str: str, special_ids: Set[int], vocab_size: int) -> None:
        """
        For a special token, also collect the BPE subtokens that compose it.

        This avoids the duplication bug (e.g. "assistantassistant") that occurs
        when the special token is kept but its subtokens are removed.
        """
        try:
            # tokenizer.tokenize() returns the BPE decomposition
            sub_tokens = tokenizer.tokenize(tok_str)
            if not sub_tokens:
                return
            for sub_tok in sub_tokens:
                sub_id = tokenizer.convert_tokens_to_ids(sub_tok)
                if sub_id is not None and 0 <= sub_id < vocab_size:
                    special_ids.add(sub_id)
                    log.debug("  BPE subtoken kept: %r -> ID %d (for %r)", sub_tok, sub_id, tok_str)
        except Exception:
            pass

    def analyse(self) -> Dict[str, int]:
        """Analyze each token in the vocabulary and categorize by script."""
        log.info("=== Vocabulary analysis (%d tokens) ===", self.vocab_size)
        log.info("Special tokens to keep: %d", len(self.special_ids))
        log.debug("Special IDs: %s", sorted(self.special_ids))

        t0 = time.time()
        for tid in tqdm.tqdm(range(self.vocab_size), desc="Analysis"):
            try:
                token = self.tokenizer.decode([tid])
            except Exception:
                token = self.tokenizer.convert_ids_to_tokens(tid)

            scripts = detect_scripts(token)
            for s in scripts:
                self.script_counts[s] = self.script_counts.get(s, 0) + 1
            if len(scripts) > 1:
                self.mixed_count += 1

            if (
                tid in self.special_ids
                or scripts & self.keep_scripts
                or not (scripts & self.remove_scripts)
            ):
                self.keep_ids.add(tid)
            else:
                self.remove_ids.add(tid)

        log.info("Analysis finished in %.1f s", time.time() - t0)
        self._summary()
        return self.script_counts

    def _summary(self) -> None:
        """Print an analysis summary."""
        log.info("-" * 60)
        log.info("Breakdown by script:")
        for s in sorted(self.script_counts, key=self.script_counts.get, reverse=True):
            c = self.script_counts[s]
            p = c / self.vocab_size * 100
            lbl = SCRIPT_LABELS.get(s, s)
            act = (
                "[OK] KEEP" if s in self.keep_scripts
                else "[XX] REMOVE" if s in self.remove_scripts
                else "[??] UNKNOWN"
            )
            log.info("  %-35s %6d  (%5.1f%%)  %s", lbl, c, p, act)
        if self.mixed_count > 0:
            mp = self.mixed_count / self.vocab_size * 100
            log.info("  %-35s %6d  (%5.1f%%)  [!!] MIXED", "Unknown / Mixed", self.mixed_count, mp)
        log.info("-" * 60)
        log.info("Keep    : %d tokens", len(self.keep_ids))
        log.info("Remove  : %d tokens", len(self.remove_ids))
        log.info(
            "New vocab : %d  (reduction %.1f%%)",
            len(self.keep_ids),
            (1 - len(self.keep_ids) / self.vocab_size) * 100,
        )

    def id_mapping(self) -> Dict[int, int]:
        """Return the old_id -> new_id mapping."""
        return {oid: nid for nid, oid in enumerate(sorted(self.keep_ids))}
