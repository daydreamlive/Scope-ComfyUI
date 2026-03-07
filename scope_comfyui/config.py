"""Load plugin configuration from config.yaml.

The config file lives alongside the plugin code and controls how the
embedded ComfyUI execution engine finds custom nodes, models, and other
resources.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict[str, Any]:
    """Load and validate config.yaml, returning a dict.

    Returns an empty dict if the file is missing or contains only comments.
    """
    if not CONFIG_PATH.exists():
        logger.info("No config.yaml found at %s, using defaults", CONFIG_PATH)
        return {}

    with open(CONFIG_PATH) as f:
        raw = yaml.safe_load(f)

    if raw is None:
        return {}

    if not isinstance(raw, dict):
        logger.warning("config.yaml should be a YAML mapping, got %s", type(raw).__name__)
        return {}

    return raw


def build_comfyui_configuration(plugin_config: dict[str, Any]) -> Any | None:
    """Convert plugin config into a ComfyUI Configuration object.

    Maps our config.yaml keys to a comfy.cli_args_types.Configuration instance.
    The Configuration class is a dict subclass with attribute access, which
    the EmbeddedComfyClient and ComfyUI internals expect.

    Returns None if no configuration is needed (all defaults).

    Configuration keys used:
        cwd:                        primary base path
        base_paths:                 additional search paths
        extra_model_paths_config:   YAML files for fine-grained model paths
        disable_all_custom_nodes:   block all custom nodes
        whitelist_custom_nodes:     allow specific nodes when disabled
        blacklist_custom_nodes:     block specific nodes (glob patterns)
    """
    if not plugin_config:
        return None

    kwargs: dict[str, Any] = {}

    # base_path -> cwd (expanded)
    base_path = plugin_config.get("base_path")
    if base_path is not None:
        kwargs["cwd"] = str(Path(base_path).expanduser().resolve())

    # base_paths -> base_paths (each expanded)
    base_paths = plugin_config.get("base_paths")
    if base_paths:
        kwargs["base_paths"] = [
            str(Path(p).expanduser().resolve()) for p in base_paths
        ]

    # extra_model_paths_config -> extra_model_paths_config (each expanded)
    extra_configs = plugin_config.get("extra_model_paths_config")
    if extra_configs:
        kwargs["extra_model_paths_config"] = [
            str(Path(p).expanduser().resolve()) for p in extra_configs
        ]

    # Custom node filtering (pass through directly)
    for key in ("disable_all_custom_nodes", "whitelist_custom_nodes", "blacklist_custom_nodes"):
        if key in plugin_config:
            kwargs[key] = plugin_config[key]

    if not kwargs:
        return None

    from comfy.cli_args_types import Configuration

    return Configuration(**kwargs)
