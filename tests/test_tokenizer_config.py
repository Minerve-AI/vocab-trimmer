#!/usr/bin/env python3
"""Tests for core/tokenizer_config.py"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# Add the parent directory to the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.tokenizer_config import parse_tokenizer_config, parse_model_config


def test_parse_added_tokens_decoder():
    """IDs from added_tokens_decoder must be extracted."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "added_tokens_decoder": {
                "151643": {"content": "test1", "id": 151643},
                "151644": {"content": "test2", "id": 151644},
                "255129": {"content": "test3", "id": 255129},
            },
            "eos_token_id": 151645,
            "pad_token_id": 151643,
        }
        config_file = Path(tmpdir) / "tokenizer_config.json"
        with open(config_file, "w") as f:
            json.dump(config, f)

        result = parse_tokenizer_config(Path(tmpdir))
        assert 151643 in result.ids, "added_tokens_decoder ID 151643"
        assert 151644 in result.ids, "added_tokens_decoder ID 151644"
        assert 255129 in result.ids, "added_tokens_decoder ID 255129"
        assert 151645 in result.ids, "eos_token_id"
        print("[OK] test_parse_added_tokens_decoder")


def test_parse_special_token_strings():
    """Strings from additional_special_tokens and extra_special_tokens must be retrieved."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "extra_special_tokens": {
                "thinking": "",
                "ending_thinking": "",
            },
            "additional_special_tokens": [
                "<|user|>",
                "<|assistant|>",
                "<|system|>",
            ],
        }
        config_file = Path(tmpdir) / "tokenizer_config.json"
        with open(config_file, "w") as f:
            json.dump(config, f)

        result = parse_tokenizer_config(Path(tmpdir))
        assert "<|user|>" in result.strings_to_resolve
        assert "<|assistant|>" in result.strings_to_resolve
        assert "<|system|>" in result.strings_to_resolve
        print("[OK] test_parse_special_token_strings")


def test_parse_model_config():
    """IDs from config.json must be extracted."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "eos_token_id": 248044,
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
        }
        config_file = Path(tmpdir) / "config.json"
        with open(config_file, "w") as f:
            json.dump(config, f)

        result = parse_model_config(Path(tmpdir))
        assert 248044 in result.ids, "eos_token_id"
        assert 248056 in result.ids, "image_token_id"
        assert 248057 in result.ids, "video_token_id"
        assert 248053 in result.ids, "vision_start_token_id"
        assert 248054 in result.ids, "vision_end_token_id"
        print("[OK] test_parse_model_config")


def test_empty_config():
    """A directory without a config file must return an empty set."""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = parse_tokenizer_config(Path(tmpdir))
        assert result.ids == set()
        assert result.strings_to_resolve == []
        print("[OK] test_empty_config")


if __name__ == "__main__":
    test_parse_added_tokens_decoder()
    test_parse_special_token_strings()
    test_parse_model_config()
    test_empty_config()
    print("\nAll tests passed!")
