#!/usr/bin/env python
"""D1: mask-gated appearance residual for smile (AU12) — appearance-renderer-plan §1, D0-corrected.

The engine (D0): reconstruction against a REAL expressive frame is the only ungameable signal. Setup:
mine neutral→smile pairs per identity (A: AU12<0.1, B: AU12>0.5); render A's texture on B's smile geometry
(nvdiffrast) — this has B's SHAPE but A's NEUTRAL appearance (no teeth/folds = our failure case). A
mask-gated residual generator synthesizes appearance ONLY where needed and composites over the warped
render; supervised to reconstruct REAL B:
    out = α·RGB_app + (1-α)·warped_render ;  loss = L1/VGG(out, B) + adversarial + λα·|α|
NO AU loss in D1.0 — we test whether real-target reconstruction ALONE makes the smile land on a HELD-OUT
detector (graded separately by m3_d1_grade / OF3). Identity is preserved by the (1-α) pass-through.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_d1_appear.py --n-chunks 60 --steps 8000 --amp --wandb
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_neural_render import render_buffers, OUR, CHIP, TESS, V

AU12 = 9
OUTDIR = "/scratch/ljchang/pyfeat_generator/d1"


class UNetA(nn.Module):
    """refine3d U-Net, in_ch conditioning → 4ch = RGB appearance (3) + attention mask α (1)."""
    def __init__(self, in_ch=7, c=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        def up(i, o): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        self.e1, self.e2, self.e3, self.e4 = blk(in_ch, c), blk(c, c * 2), blk(c * 2, c * 4), blk(c * 4, c * 8)
        self.d4, self.d3, self.d2 = up(c * 8, c * 4), up(c * 8, c * 2), up(c * 4, c)
        self.d1 = nn.ConvTranspose2d(c * 2, 4, 4, 2, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
        d = self.d4(e4); d = self.d3(torch.cat([d, e3], 1)); d = self.d2(torch.cat([d, e2], 1))
        o = self.d1(torch.cat([d, e1], 1))
        return torch.sigmoid(o[:, :3]), torch.sigmoid(o[:, 3:4])     # RGB_app, α


class UNetA2(nn.Module):
    """UNetA + #1 geometry-buffer conditioning (in_ch=11: render,source,cov,normal,disocc) + #2 bilinear upsampling."""
    def __init__(self, in_ch=11, c=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        def up(i, o): return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                           nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())   # bilinear → no checkerboard
        self.e1, self.e2, self.e3, self.e4 = blk(in_ch, c), blk(c, c * 2), blk(c * 2, c * 4), blk(c * 4, c * 8)
        self.d4, self.d3, self.d2 = up(c * 8, c * 4), up(c * 8, c * 2), up(c * 4, c)
        self.d1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(c * 2, 4, 3, 1, 1))

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
        d = self.d4(e4); d = self.d3(torch.cat([d, e3], 1)); d = self.d2(torch.cat([d, e2], 1))
        o = self.d1(torch.cat([d, e1], 1))
        return torch.sigmoid(o[:, :3]), torch.sigmoid(o[:, 3:4])

