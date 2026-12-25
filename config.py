#!/usr/bin/env python3
"""
Vocabulary Trimmer configuration.

This file contains the constants and default values used
by the rest of the application.
"""
from __future__ import annotations

VERSION = "1.2.0"

# Supported formats
FORMATS = ("safetensors", "gguf")
DEFAULT_FORMAT = "safetensors"

# Default scripts
DEFAULT_KEEP = {"Latin", "Greek"}

# Available scripts (from core.utils.SCRIPT_LABELS)
# Dynamic import to avoid circular imports
ALL_SCRIPTS = None  # Filled at runtime from core.utils

# Default device
DEFAULT_DEVICE = "auto"
DEFAULT_DTYPE = "auto"
DEFAULT_PAD_TO = 0
