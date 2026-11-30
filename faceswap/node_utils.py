"""Shared helpers used by both ComfyUI swap node wrappers.

Lives under `faceswap/` rather than `nodes/` so the node files share it
without importing each other.
"""

from __future__ import annotations
from typing import List

import numpy as np
import torch
from PIL import Image


def stack_masks(masks: List[Image.Image]) -> torch.Tensor:
    """Stack a list of L-mode PIL masks into a ComfyUI MASK tensor (B,H,W)."""
    arrs = [np.asarray(m.convert("L"), dtype=np.float32) / 255.0 for m in masks]
    max_h = max(a.shape[0] for a in arrs)
    max_w = max(a.shape[1] for a in arrs)
    padded = []
    for a in arrs:
        if a.shape != (max_h, max_w):
            buf = np.zeros((max_h, max_w), dtype=np.float32)
            buf[:a.shape[0], :a.shape[1]] = a
            a = buf
        padded.append(a)
    return torch.from_numpy(np.stack(padded, axis=0))
