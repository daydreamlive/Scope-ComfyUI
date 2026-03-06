"""In-memory tensor bridge between Scope and ComfyUI.

Provides a registry for passing image tensors directly between Scope's
pipeline __call__ and ComfyUI nodes without writing to disk.

Custom nodes:
- ScopeTensorImage: input node that pops tensors from the registry.
- ScopeTensorOutput: output node that returns image tensors in-memory
  (replaces PreviewImage/SaveImage to avoid disk I/O).
- ScopeTensorAudioOutput: output node that returns audio tensors in-memory
  (captures AUDIO type output from nodes like AceStep).
"""

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tensor registry
# ---------------------------------------------------------------------------

_tensor_store: dict[str, Any] = {}


def store_tensor(tensor_id: str, value: Any) -> None:
    """Store a value in the registry under the given ID."""
    _tensor_store[tensor_id] = value


def pop_tensor(tensor_id: str) -> Any:
    """Remove and return a value from the registry.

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


class ScopeTensorAudioInput:
    """ComfyUI node that loads an audio dict from the in-memory registry.

    Returns the ComfyUI AUDIO type: {"waveform": Tensor(B,C,S), "sample_rate": int}.
    """

    CATEGORY = "scope"
    FUNCTION = "execute"
    RETURN_TYPES = ("AUDIO",)
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "tensor_id": ("STRING",),
            }
        }

    @classmethod
    def IS_CHANGED(cls, tensor_id: str) -> str:
        return tensor_id

    def execute(self, tensor_id: str) -> tuple[dict]:
        if not tensor_id:
            # No audio input provided; return silent mono audio
            waveform = torch.zeros(1, 1, 1, dtype=torch.float32)
            return ({"waveform": waveform, "sample_rate": 44100},)
        audio = pop_tensor(tensor_id)
        return (audio,)


class ScopeFloatInput:
    """ComfyUI node that loads a float value from the in-memory registry."""

    CATEGORY = "scope"
    FUNCTION = "execute"
    RETURN_TYPES = ("FLOAT",)
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "tensor_id": ("STRING",),
            }
        }

    @classmethod
    def IS_CHANGED(cls, tensor_id: str) -> str:
        return tensor_id

    def execute(self, tensor_id: str) -> tuple[list[float]]:
        if not tensor_id:
            return ([1.0],)
        value = pop_tensor(tensor_id)
        return (value,)


class ScopeTensorAudioOutput:
    """ComfyUI OUTPUT_NODE that captures audio tensors in-memory.

    Accepts the ComfyUI AUDIO type (dict with "waveform" tensor and
    "sample_rate" int) and returns it through the ui dict so it stays
    in-process without disk I/O.
    """

    CATEGORY = "scope"
    FUNCTION = "execute"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "audio": ("AUDIO",),
            }
        }

    def execute(self, audio: dict) -> dict:
        # audio is {"waveform": Tensor(B, C, S), "sample_rate": int}
        # Wrap in a list to prevent ComfyUI's ui-flattening from breaking it.
        return {"ui": {"audio": [audio]}}
