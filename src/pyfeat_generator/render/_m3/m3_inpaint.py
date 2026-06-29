#!/usr/bin/env python
"""Unified disocclusion inpainter — self-supervised on REAL open mouths.

The field-standard fix (spec §12): mask the disoccluded region, let a learned net inpaint it. We mine
real open-mouth frames (jawOpen high → real teeth/tongue visible), MASK the mouth interior, and train a
mask-conditioned U-Net to reconstruct it from surrounding context. At edit time the same net fills the
interior that a jaw-open edit reveals (where the source has no pixels). Mask-conditioned so it extends
to gaze/re-pose disocclusion later — same net, different mask.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_inpaint.py --steps 4000 --amp --compile --wandb
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster on MPS/CPU
from pyfeat_generator.render._m3.m3_mouth_interior import RING

OUR = "/scratch/ljchang/pyfeat_generator/celebvhq"
CHIP = "/scratch/ljchang/au_deep/chips_v25_celebvhq"
JAWOPEN = 24


class InpaintUNet(nn.Module):
    """4ch (blanked RGB + mask) → 3ch inpainted RGB."""
    def __init__(self, c=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())
        self.e1, self.e2, self.e3, self.e4 = blk(4, c), blk(c, c * 2), blk(c * 2, c * 4), blk(c * 4, c * 4)
        self.d3, self.d2, self.d1 = blk(c * 8, c * 2), blk(c * 4, c), blk(c * 2, c)
        self.out = nn.Conv2d(c, 3, 3, 1, 1)
        self.pool = nn.MaxPool2d(2); self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        d = self.d3(torch.cat([self.up(e4), e3], 1))
        d = self.d2(torch.cat([self.up(d), e2], 1))
        d = self.d1(torch.cat([self.up(d), e1], 1))
        return torch.sigmoid(self.out(d))


def interior_masks(glctx, meshes, H=256, zscale=4.0, dilate=4):
    """meshes (N,478,3) → mouth-interior coverage masks (N,1,H,W)."""
    ring = meshes[:, RING]; cen = ring.mean(1, keepdim=True)
    vv = torch.cat([ring, cen], 1); R = len(RING)
    tri = torch.tensor([[R, i, (i + 1) % R] for i in range(R)], dtype=torch.int32, device=meshes.device)
    x = vv[..., 0] * 2 - 1; y = 1 - vv[..., 1] * 2; z = vv[..., 2] * zscale
    pos = torch.stack([x, y, z, torch.ones_like(x)], -1).contiguous()
    rast, _ = dr.rasterize(glctx, pos, tri, (H, H))
    m = (rast[..., 3] > 0).float().flip(1)[:, None]
    if dilate:
        m = F.max_pool2d(m, dilate * 2 + 1, 1, dilate)
    return m

