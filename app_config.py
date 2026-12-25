"""
Vocab Trimmer - Configuration management (save / load JSON).
"""
import json
import os
from pathlib import Path

# Config file path (next to the main script)
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "trimmer_config.json")

# Default values
DEFAULTS = {
    "models_path": "",       # Path to the root models folder
}


def get_default_models_path():
    """
    Return the default path of the models folder.
    If models_path is empty, use ../models/ (one level up).
    """
    base = Path(__file__).resolve().parent.parent / "models"
    return str(base)


def resolve_models_path():
    """
    Resolve the effective models folder path.
    - If configured in the JSON, use it.
    - Otherwise, return the default path (../models/).
    """
    config = load_config()
    path = config.get("models_path", "").strip()
    if not path:
        path = get_default_models_path()
    return path


def load_config():
    """
    Load the configuration from the JSON file.
    Returns a dict with all values (defaults + overrides).
    """
    config = dict(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for key, default_val in DEFAULTS.items():
                config[key] = saved.get(key, default_val)
        except (json.JSONDecodeError, IOError) as e:
            print(f"[WARN] Could not load the config: {e}")
    return config


def save_config(config):
    """
    Save the configuration to the JSON file.
    """
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        return True
    except IOError as e:
        print(f"[ERROR] Could not save the config: {e}")
        return False


def get_models_path():
    """Return the configured models path (or empty string if not configured)."""
    config = load_config()
    return config.get("models_path", "")


def set_models_path(path):
    """Update and save the models path."""
    config = load_config()
    config["models_path"] = path
    return save_config(config)
