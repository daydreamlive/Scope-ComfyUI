"""Tensor conversion between Scope and ComfyUI image formats.

Scope input:  list of (1, H, W, C) uint8 tensors in [0, 255]
ComfyUI IMAGE: (B, H, W, C) float32 in [0, 1]
Scope output: (T, H, W, C) float32 in [0, 1]
"""

import torch


def comfyui_to_scope_output(images: torch.Tensor) -> torch.Tensor:
    """Convert ComfyUI output IMAGE tensor to Scope output format.

    Args:
        images: Tensor of shape (B, H, W, C) float32 in [0, 1].

    Returns:
        Tensor of shape (T, H, W, C) float32 clamped to [0, 1].
    """
    return images.clamp(0, 1)


def scope_frame_to_hwc(frame: torch.Tensor) -> torch.Tensor:
    """Extract a single (H, W, C) tensor from a Scope frame.

    Args:
        frame: Tensor of shape (1, H, W, C) uint8 in [0, 255].

    Returns:
        Tensor of shape (H, W, C) float32 in [0, 1].
    """
    return frame.squeeze(0).to(dtype=torch.float32) / 255.0
