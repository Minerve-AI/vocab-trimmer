#!/usr/bin/env python3
"""
Analyze tokenizer_config.json and config.json to extract all token IDs
to keep.

This module is independent of the model and the tokenizer. It only reads the
JSON files and returns a TokenizerConfigResult object containing:
  - ids : set of explicit IDs to keep
  - strings_to_resolve : list of strings to resolve via a loaded tokenizer
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Set

from .utils import log


class TokenizerConfigResult:
    """Result of parsing the config files."""

    def __init__(self):
        self.ids: Set[int] = set()
        self.strings_to_resolve: List[str] = []

    def add_id(self, tid: int) -> None:
        self.ids.add(tid)

    def add_string(self, tok_str: str) -> None:
        if tok_str and tok_str not in self.strings_to_resolve:
            self.strings_to_resolve.append(tok_str)

    def merge(self, other: "TokenizerConfigResult") -> None:
        self.ids.update(other.ids)
        for s in other.strings_to_resolve:
            self.add_string(s)

    @property
    def all_ids(self) -> Set[int]:
        return self.ids

    def __repr__(self) -> str:
        return (
            f"TokenizerConfigResult(ids={len(self.ids)}, "
            f"strings={len(self.strings_to_resolve)})"
        )


def parse_tokenizer_config(model_path: Path) -> TokenizerConfigResult:
    """
    Analyze tokenizer_config.json and extract the IDs + strings to keep.

    Sources examined:
      - added_tokens_decoder   : explicit IDs
      - additional_special_tokens : strings to resolve
      - extra_special_tokens   : strings to resolve
      - *_token_id             : explicit IDs
      - eos/pad/unk/bos_token  : strings to resolve

    Args:
        model_path: Path to the model directory

    Returns:
        TokenizerConfigResult with IDs and strings to resolve.
    """
    config_file = model_path / "tokenizer_config.json"
    if not config_file.exists():
        log.warning("tokenizer_config.json not found in %s", model_path)
        return TokenizerConfigResult()

    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    result = TokenizerConfigResult()

    _parse_added_tokens_decoder(config, result)
    _parse_additional_special_tokens(config, result)
    _parse_extra_special_tokens(config, result)
    _parse_token_id_keys(config, result)
    _parse_main_tokens(config, result)

    log.info(
        "tokenizer_config.json: %d IDs + %d strings to resolve",
        len(result.ids), len(result.strings_to_resolve),
    )
    return result


def parse_model_config(model_path: Path) -> TokenizerConfigResult:
    """
    Analyze config.json and extract the special token IDs.

    Sources examined:
      - *_token_id : explicit IDs (eos, bos, pad, unk, image, video, vision, etc.)

    Args:
        model_path: Path to the model directory

    Returns:
        TokenizerConfigResult with the IDs found.
    """
    config_file = model_path / "config.json"
    if not config_file.exists():
        log.warning("config.json not found in %s", model_path)
        return TokenizerConfigResult()

    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    result = TokenizerConfigResult()

    for key, val in config.items():
        if not key.endswith("_token_id") and not key.endswith("_id"):
            continue
        if isinstance(val, int):
            result.add_id(val)
            log.debug("  config.json %s: %d", key, val)
        elif isinstance(val, list):
            for v in val:
                if isinstance(v, int):
                    result.add_id(v)
                    log.debug("  config.json %s (list): %d", key, v)

    log.info("config.json: %d IDs found", len(result.ids))
    return result


# -- Private functions --


def _parse_added_tokens_decoder(config: dict, result: TokenizerConfigResult) -> None:
    """Extract IDs from added_tokens_decoder (explicit IDs)."""
    added_decoder = config.get("added_tokens_decoder", {})
    for tid_str, tok_info in added_decoder.items():
        try:
            tid = int(tid_str)
            result.add_id(tid)
            log.debug("  added_tokens_decoder: %r -> ID %d", tok_info.get("content"), tid)
        except (ValueError, TypeError):
            pass


def _parse_additional_special_tokens(config: dict, result: TokenizerConfigResult) -> None:
    """Extract strings from additional_special_tokens (to resolve later)."""
    for tok_str in config.get("additional_special_tokens", []):
        if isinstance(tok_str, str):
            result.add_string(tok_str)


def _parse_extra_special_tokens(config: dict, result: TokenizerConfigResult) -> None:
    """Extract strings from extra_special_tokens (to resolve later)."""
    for key, tok_str in config.get("extra_special_tokens", {}).items():
        if isinstance(tok_str, str):
            result.add_string(tok_str)


def _parse_token_id_keys(config: dict, result: TokenizerConfigResult) -> None:
    """Extract all IDs from keys ending with _token_id or _id."""
    for key, val in config.items():
        if not key.endswith("_token_id") and not key.endswith("_id"):
            continue
        if isinstance(val, int):
            result.add_id(val)
            log.debug("  %s: %d", key, val)
        elif isinstance(val, list):
            for v in val:
                if isinstance(v, int):
                    result.add_id(v)
                    log.debug("  %s (list): %d", key, v)


def _parse_main_tokens(config: dict, result: TokenizerConfigResult) -> None:
    """Main tokens are already covered by _parse_token_id_keys.

    Safety net for non-standard formats (strings instead of IDs).
    """
    for key in ("eos_token", "pad_token", "unk_token", "bos_token"):
        tok_str = config.get(key)
        if isinstance(tok_str, str):
            result.add_string(tok_str)
