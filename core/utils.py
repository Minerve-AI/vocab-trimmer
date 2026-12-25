#!/usr/bin/env python3
"""Common utilities: logging, Unicode script detection, helpers."""
from __future__ import annotations

import datetime, logging, os, sys, unicodedata
from pathlib import Path
from typing import Dict, Set

import regex

# -- Unicode scripts -> labels --
SCRIPT_LABELS: Dict[str, str] = {
    "Latin":      "Latin (EN, FR, DE, ES, IT, PT, NL, PL, RO, HU)",
    "Greek":      "Greek",
    "Cyrillic":   "Cyrillic (RU, UK, BG, SR, MK)",
    "Arabic":     "Arabic",
    "Hebrew":     "Hebrew",
    "CJK":        "Chinese / Japanese / Korean",
    "Devanagari": "Devanagari (Hindi, Nepali, Marathi)",
    "Bengali":    "Bengali",
    "Gurmukhi":   "Gurmukhi (Punjabi)",
    "Gujarati":   "Gujarati",
    "Tamil":      "Tamil",
    "Telugu":     "Telugu",
    "Kannada":    "Kannada",
    "Malayalam":  "Malayalam",
    "Thai":       "Thai",
    "Lao":        "Lao",
    "Myanmar":    "Burmese",
    "Khmer":      "Khmer",
    "Georgian":   "Georgian",
    "Armenian":   "Armenian",
    "Ethiopic":   "Ethiopic (Ge'ez)",
    "Tibetan":    "Tibetan",
    "Sinhala":    "Sinhala",
    "Mongolian":  "Mongolian",
    "Emoji":      "Visual emoji",
    "Braille":     "Braille",
    "Unknown":    "Unknown / Mixed",
}

SCRIPT_PATTERNS = {
    "CJK":        r"[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]",
    "Cyrillic":   r"\p{Script=Cyrillic}",
    "Arabic":     r"\p{Script=Arabic}",
    "Hebrew":     r"\p{Script=Hebrew}",
    "Devanagari": r"\p{Script=Devanagari}",
    "Greek":      r"\p{Script=Greek}",
    "Latin":      r"\p{Script=Latin}",
    "Thai":       r"\p{Script=Thai}",
    "Tamil":      r"\p{Script=Tamil}",
    "Bengali":    r"\p{Script=Bengali}",
    "Gujarati":   r"\p{Script=Gujarati}",
    "Gurmukhi":   r"\p{Script=Gurmukhi}",
    "Telugu":     r"\p{Script=Telugu}",
    "Kannada":    r"\p{Script=Kannada}",
    "Malayalam":  r"\p{Script=Malayalam}",
    "Myanmar":    r"\p{Script=Myanmar}",
    "Khmer":      r"\p{Script=Khmer}",
    "Lao":        r"\p{Script=Lao}",
    "Georgian":   r"\p{Script=Georgian}",
    "Armenian":   r"\p{Script=Armenian}",
    "Ethiopic":   r"\p{Script=Ethiopic}",
    "Tibetan":    r"\p{Script=Tibetan}",
    "Sinhala":    r"\p{Script=Sinhala}",
    "Mongolian":  r"\p{Script=Mongolian}",
}

_script_cache: Dict[str, Set[str]] = {}


def detect_scripts(text: str) -> Set[str]:
    """Detect the Unicode scripts present in a text."""
    if text in _script_cache:
        return _script_cache[text]
    scripts: Set[str] = set()
    for ch in text:
        if ch in (" ", "\t", "\n", "\r", "\x00", "\xff"):
            continue
        try:
            cat = unicodedata.category(ch)
            if cat.startswith("C"):
                continue
            name = unicodedata.name(ch, "").upper()
            if "CJK" in name or "HANGUL" in name or "HIRAGANA" in name or "KATAKANA" in name:
                scripts.add("CJK")
            elif "CYRILLIC" in name: scripts.add("Cyrillic")
            elif "ARABIC" in name: scripts.add("Arabic")
            elif "HEBREW" in name: scripts.add("Hebrew")
            elif "DEVANAGARI" in name: scripts.add("Devanagari")
            elif "BENGALI" in name: scripts.add("Bengali")
            elif "GURMUKHI" in name: scripts.add("Gurmukhi")
            elif "GUJARATI" in name: scripts.add("Gujarati")
            elif "TAMIL" in name: scripts.add("Tamil")
            elif "TELUGU" in name: scripts.add("Telugu")
            elif "KANNADA" in name: scripts.add("Kannada")
            elif "MALAYALAM" in name: scripts.add("Malayalam")
            elif "THAI" in name: scripts.add("Thai")
            elif "LAO" in name: scripts.add("Lao")
            elif "MYANMAR" in name: scripts.add("Myanmar")
            elif "KHMER" in name: scripts.add("Khmer")
            elif "GEORGIAN" in name: scripts.add("Georgian")
            elif "ARMENIAN" in name: scripts.add("Armenian")
            elif "ETHIOPIC" in name or "GE'EZ" in name: scripts.add("Ethiopic")
            elif "TIBETAN" in name: scripts.add("Tibetan")
            elif "SINHALA" in name: scripts.add("Sinhala")
            elif "MONGOLIAN" in name: scripts.add("Mongolian")
            elif "GREEK" in name: scripts.add("Greek")
            elif "LATIN" in name: scripts.add("Latin")
        except (ValueError, OverflowError):
            pass
    # Fallback regex
    if not scripts:
        for sname, pat in SCRIPT_PATTERNS.items():
            if regex.search(pat, text):
                scripts.add(sname)
    # Emoji / Braille detection (always, even if other scripts were already found)
    for ch in text:
        code = ord(ch)
        if 0x2800 <= code <= 0x28FF:
            scripts.add("Braille")
        elif 0x1F000 <= code <= 0x1F6FF or 0x1F900 <= code <= 0x1FAFF:
            scripts.add("Emoji")
        elif 0x2600 <= code <= 0x27BF:
            scripts.add("Emoji")
        elif 0x231A <= code <= 0x231B or 0x23E9 <= code <= 0x23F3 or 0x23F8 <= code <= 0x23FA:
            scripts.add("Emoji")
        elif 0x2B50 <= code <= 0x2B55:
            scripts.add("Emoji")
    if not scripts:
        scripts.add("Latin")  # punctuation, symbols -> kept
    _script_cache[text] = scripts
    return scripts


# -- Global logger --
LOG_FMT = "%(asctime)s [%(levelname)-7s] %(name)s | %(message)s"
log = logging.getLogger("vt")
log.setLevel(logging.DEBUG)


def _clear_handlers():
    """Clear existing handlers to avoid duplicates."""
    for h in log.handlers[:]:
        h.close()
        log.removeHandler(h)


def setup_logging(console_level: str = "INFO") -> logging.Logger:
    """Configure logging: console + auto file in logs/."""
    _clear_handlers()

    # Console -- force UTF-8 encoding on Windows
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, console_level.upper()))
    ch.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        import io
        ch.stream = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
        )
    log.addHandler(ch)

    # Auto log file in logs/<timestamp>_trim.log
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fh = logging.FileHandler(logs_dir / f"{ts}_trim.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(LOG_FMT, datefmt="%Y-%m-%d %H:%M:%S"))
    log.addHandler(fh)

    return log


# -- Raw write helper (independent of the logger) --
def raw_log(msg: str) -> None:
    """Write a raw message to trim_output.log (for GUI debug)."""
    try:
        with open("trim_output.log", "a", encoding="utf-8") as f:
            f.write(f"[RAW] {msg}\n")
            f.flush()
    except Exception:
        pass
