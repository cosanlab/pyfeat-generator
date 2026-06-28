"""Utility functions for FaceEditor — ported verbatim from scripts/m3_live.py."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def paste_back(frame, chip, mask, affine):
    """frame (3,H,W), chip (3,256,256), mask (1,256,256) all float[0,1]; affine (origin_x,origin_y,side).
    Warps the edited chip + mask into the frame via the inverse crop affine and alpha-blends."""
    _, H, W = frame.shape
    ox, oy, side = [float(v) for v in affine]
    ys, xs = torch.meshgrid(torch.arange(H, device=frame.device).float(),
                            torch.arange(W, device=frame.device).float(), indexing="ij")
    gx = 2 * (xs + 0.5 - ox) / side - 1
    gy = 2 * (ys + 0.5 - oy) / side - 1
    grid = torch.stack((gx, gy), -1)[None]
    warp = F.grid_sample(chip[None], grid, align_corners=False, padding_mode="zeros")[0]
    wmask = F.grid_sample(mask[None], grid, align_corners=False, padding_mode="zeros")[0]
    return (frame * (1 - wmask) + warp * wmask).clamp(0, 1)
