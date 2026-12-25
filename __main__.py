#!/usr/bin/env python3
"""Allows execution via `python -m vocab_trimmer`."""
import sys
from pathlib import Path

# Add the parent directory to the path (for relative imports)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vocab_runner import cli

cli()
