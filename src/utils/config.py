"""Configuration loading and printing utilities."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Union

logger = logging.getLogger(__name__)


def open_config(config_path: str) -> Dict[str, Any]:
    """Load a JSON configuration file.

    Args:
        config_path: Path to the JSON configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        config = json.load(f)
    logger.info("Loaded config from %s", config_path)
    return config


def print_config(config: Union[str, Dict], sort: bool = False, indents: int = 4) -> None:
    """Pretty-print a configuration dictionary or JSON string.

    Args:
        config: Configuration as a dict or JSON string.
        sort: Whether to sort keys in the output.
        indents: Number of spaces for indentation.
    """
    if isinstance(config, str):
        print(json.dumps(json.loads(config), sort_keys=sort, indent=indents))
    elif isinstance(config, dict):
        print(json.dumps(config, sort_keys=sort, indent=indents))
    else:
        raise ValueError(f"Unsupported config type: {type(config)}")
