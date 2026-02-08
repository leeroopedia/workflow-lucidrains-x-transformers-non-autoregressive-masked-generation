"""Configuration loading and validation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    return config


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply dot-notation overrides to a config dictionary.

    Example:
        apply_overrides(config, ["model.dim=256", "training.batch_size=32"])

    Args:
        config: Base configuration dictionary.
        overrides: List of "key.subkey=value" strings.

    Returns:
        Modified configuration dictionary.
    """
    for override in overrides:
        key_path, _, value = override.partition("=")
        if not value:
            raise ValueError(f"Invalid override format: {override!r}. Expected 'key=value'.")

        keys = key_path.split(".")
        d = config
        for k in keys[:-1]:
            if k not in d or not isinstance(d[k], dict):
                d[k] = {}
            d = d[k]

        # Attempt type coercion
        d[keys[-1]] = _coerce_value(value)

    return config


def _coerce_value(value: str) -> Any:
    """Coerce a string value to an appropriate Python type."""
    if value.lower() in ("true", "yes"):
        return True
    if value.lower() in ("false", "no"):
        return False
    if value.lower() == "none":
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value
