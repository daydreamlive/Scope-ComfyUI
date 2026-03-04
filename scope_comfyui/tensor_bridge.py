"""In-memory tensor bridge between Scope and ComfyUI.

Provides a registry for passing image tensors directly between Scope's
pipeline __call__ and ComfyUI nodes without writing to disk.

Custom nodes:
- ScopeTensorImage: input node that pops tensors from the registry.
- ScopeTensorOutput: output node that returns image tensors in-memory
  (replaces PreviewImage/SaveImage to avoid disk I/O).
"""

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tensor registry
# ---------------------------------------------------------------------------

_tensor_store: dict[str, torch.Tensor] = {}


def store_tensor(tensor_id: str, tensor: torch.Tensor) -> None:
    """Store a tensor in the registry under the given ID."""
    _tensor_store[tensor_id] = tensor


def pop_tensor(tensor_id: str) -> torch.Tensor:
    """Remove and return a tensor from the registry.

    Raises:
        KeyError: If the tensor_id is not found.
    """
    return _tensor_store.pop(tensor_id)


def cleanup_tensors(tensor_ids: list[str]) -> None:
    """Remove any remaining tensors for the given IDs (best-effort)."""
    for tid in tensor_ids:
        _tensor_store.pop(tid, None)


# ---------------------------------------------------------------------------
# Custom ComfyUI node
# ---------------------------------------------------------------------------


class ScopeTensorImage:
    """ComfyUI node that loads an image tensor from the in-memory registry.

    Each invocation receives a unique ``tensor_id`` (UUID) so ComfyUI's
    node-level cache never returns a stale result.
    """

    CATEGORY = "scope"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "tensor_id": ("STRING",),
            }
        }

    @classmethod
    def IS_CHANGED(cls, tensor_id: str) -> str:  # noqa: F811
        # Return the tensor_id itself so ComfyUI sees a different value
        # each frame and never serves a cached result.
        return tensor_id

    def execute(self, tensor_id: str) -> tuple[torch.Tensor]:
        tensor = pop_tensor(tensor_id)
        # ComfyUI IMAGE format: (B, H, W, C) float32 [0, 1]
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        return (tensor,)


class ScopeTensorOutput:
    """ComfyUI OUTPUT_NODE that returns image tensors in-memory.

    Replaces PreviewImage/SaveImage as the output wrapper so that
    image data stays in-process without any disk I/O.
    """

    CATEGORY = "scope"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
            }
        }

    def execute(self, images: torch.Tensor) -> dict:
        # Wrap in a list so ComfyUI's ui-flattening step
        # ([y for x in uis for y in x[k]]) preserves the tensor intact.
        return {"ui": {"images": [images]}}
