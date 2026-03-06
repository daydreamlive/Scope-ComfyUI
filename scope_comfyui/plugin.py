"""Scope plugin entry point for ComfyUI workflow integration."""

import logging

from scope.core.plugins.hookspecs import hookimpl

logger = logging.getLogger(__name__)


def _fix_handler_encoding():
    """Reconfigure logging stream handlers to tolerate Unicode on Windows.

    Custom nodes may print box-drawing chars or emojis that cp1252 can't encode.
    """
    for handler in logging.root.handlers:
        stream = getattr(handler, "stream", None)
        if stream and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _ensure_nodes_loaded():
    """Force ComfyUI's lazy node proxy to resolve so NODE_CLASS_MAPPINGS is populated.

    Must be called before any workflow parsing that needs type resolution.
    Also registers the ScopeTensorImage custom node for in-memory tensor passing.
    """
    try:
        from comfy.nodes_context import get_nodes

        mappings = get_nodes().NODE_CLASS_MAPPINGS
        logger.info("ComfyUI nodes loaded: %d classes available", len(mappings))

        from .tensor_bridge import (
            ScopeFloatInput,
            ScopeTensorAudioInput,
            ScopeTensorAudioOutput,
            ScopeTensorImage,
            ScopeTensorOutput,
        )

        mappings["ScopeTensorImage"] = ScopeTensorImage
        mappings["ScopeTensorOutput"] = ScopeTensorOutput
        mappings["ScopeTensorAudioOutput"] = ScopeTensorAudioOutput
        mappings["ScopeTensorAudioInput"] = ScopeTensorAudioInput
        mappings["ScopeFloatInput"] = ScopeFloatInput
        logger.info("Registered Scope tensor bridge nodes")
    except ImportError:
        logger.debug("ComfyUI not available; node type resolution will be skipped")
    except Exception:
        logger.warning(
            "Failed to load ComfyUI nodes; type resolution may be incomplete",
            exc_info=True,
        )


@hookimpl
def register_pipelines(register):
    from .discovery import discover_and_register_workflows

    _apply_comfyui_config()

    # Snapshot root handlers before ComfyUI imports trigger main_pre, which
    # calls setup_logger() and appends a duplicate StreamHandler to root.
    root = logging.getLogger()
    handlers_before = set(root.handlers)

    _fix_handler_encoding()
    _ensure_nodes_loaded()
    discover_and_register_workflows(register)

    for handler in root.handlers[:]:
        if handler not in handlers_before:
            root.removeHandler(handler)


def _apply_comfyui_config():
    """Apply plugin config to ComfyUI's execution context before node loading.

    This ensures get_nodes() picks up the configured base_path and loads
    custom nodes from it, not just the project's own directory.
    """
    from .config import build_comfyui_configuration, load_config

    plugin_config = load_config()
    comfyui_config = build_comfyui_configuration(plugin_config)
    if comfyui_config is None:
        return

    from dataclasses import replace
    from comfy.execution_context import comfyui_execution_context, current_execution_context

    ctx = current_execution_context()
    comfyui_execution_context.set(replace(ctx, configuration=comfyui_config))
