#!/usr/bin/env python
"""Inpainter v5 — ConvNeXt-V2 FCMAE backbone. Strong masked-reconstruction priors for robust teeth.

v4 (from-scratch UNet on diverse data) fixed the worst color failure but teeth stayed face-inconsistent — the
small net lacks priors. ConvNeXt-V2's `.fcmae` weights ARE a pretrained masked autoencoder (= inpainting), so
we init from a model that already knows skin/teeth/texture at ImageNet-22k scale. Encoder (4-ch stem: masked-RGB
+ mask, timm adapts the pretrained stem) + UNet decoder → RGB; ImageNet-normalized RGB in; torch.compile.
Same self-supervised mouth-masking on the diverse union as v4.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_inpaint_v5.py --steps 6000 --amp --wandb
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import timm
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_inpaint import interior_masks, JAWOPEN

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class InpaintCNX(nn.Module):
    """ConvNeXt-V2 FCMAE encoder (4-ch) + UNet decoder → inpainted RGB."""
    def __init__(self, variant="convnextv2_base", dev="cuda"):
        super().__init__()
        self.enc = timm.create_model(f"{variant}.fcmae", features_only=True, pretrained=True, in_chans=4)
        chs = self.enc.feature_info.channels()                      # e.g. base [128,256,512,1024]
        self.register_buffer("mean", IMNET_MEAN); self.register_buffer("std", IMNET_STD)

        def up(ic, sk, oc):
            return nn.ModuleDict({"c": nn.Sequential(
                nn.Conv2d(ic + sk, oc, 3, 1, 1), nn.GroupNorm(8, oc), nn.GELU(),
                nn.Conv2d(oc, oc, 3, 1, 1), nn.GroupNorm(8, oc), nn.GELU())})
        self.u1 = up(chs[3], chs[2], chs[2]); self.u2 = up(chs[2], chs[1], chs[1])
        self.u3 = up(chs[1], chs[0], chs[0]); self.u4 = up(chs[0], 0, 64); self.u5 = up(64, 0, 32)
        self.out = nn.Conv2d(32, 3, 3, 1, 1)

    def _up(self, blk, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None: x = torch.cat([x, skip], 1)
        return blk["c"](x)

    def forward(self, x):                                           # x: (B,4,H,W) masked-RGB + mask
        xn = torch.cat([(x[:, :3] - self.mean) / self.std, x[:, 3:]], 1)
        f1, f2, f3, f4 = self.enc(xn)                              # strides 4,8,16,32
        d = self._up(self.u1, f4, f3); d = self._up(self.u2, d, f2); d = self._up(self.u3, d, f1)
        d = self._up(self.u4, d); d = self._up(self.u5, d)
        return torch.sigmoid(self.out(d))
