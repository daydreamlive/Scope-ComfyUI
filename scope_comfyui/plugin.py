"""Scope plugin entry point for ComfyUI workflow integration."""

import logging

from scope.core.plugins.hookspecs import hookimpl

logger = logging.getLogger(__name__)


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

    _ensure_nodes_loaded()
    discover_and_register_workflows(register)
