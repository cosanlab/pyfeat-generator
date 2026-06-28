#!/usr/bin/env python
"""GenCNX — ConvNeXt-V2 appearance generator initialized from the Detectorv2 FACE-pretrained backbone.

UNetA2 (D14) wins from geometry-buffer conditioning + rgb-recon. GenCNX keeps that but swaps the from-scratch
encoder for ConvNeXt-V2-tiny initialized from Detectorv2's FACE-pretrained weights (mesh/blendshape/AU
distillation over the diverse corpus → in-domain, diverse-face priors). 11-ch input (render,source,cov,normal,
disocc): the FIRST 3 channels = the warp (a face-like image) get the pretrained RGB stem priors; the other 8 are
learned conditioning. UNet decoder → (RGB, α). Same α-gated-residual composite + rgb-recon as D14.
"""
from __future__ import annotations

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class GenCNX(nn.Module):
    def __init__(self, variant="convnextv2_tiny", in_ch=11, face_init=True):
        super().__init__()
        self.enc = timm.create_model(variant, features_only=True, out_indices=(0, 1, 2, 3), in_chans=in_ch, pretrained=False)
        chs = self.enc.feature_info.channels()                      # tiny → [96,192,384,768]
        if face_init:
            from feat import Detectorv2
            det_sd = dict(Detectorv2(device="cpu").multitask.model.backbone.state_dict())   # face-pretrained (3-ch)
            stem = self.enc.state_dict()["stem_0.weight"].clone()   # (96, in_ch, 4, 4)
            stem[:, :3] = det_sd["stem_0.weight"]                   # warp channels ← pretrained RGB priors
            det_sd["stem_0.weight"] = stem
            miss, unexp = self.enc.load_state_dict(det_sd, strict=False)
            torch.set_grad_enabled(True)                            # Detectorv2 init disables global autograd
            print(f"  [GenCNX] face-init {variant}: stem {tuple(stem.shape)}, loaded (missing {len(miss)}, unexpected {len(unexp)})")
        self.register_buffer("mean", IMNET_MEAN); self.register_buffer("std", IMNET_STD)

        def up(ic, sk, oc):
            return nn.Sequential(nn.Conv2d(ic + sk, oc, 3, 1, 1), nn.GroupNorm(8, oc), nn.GELU(),
                                 nn.Conv2d(oc, oc, 3, 1, 1), nn.GroupNorm(8, oc), nn.GELU())
        self.u1 = up(chs[3], chs[2], chs[2]); self.u2 = up(chs[2], chs[1], chs[1])
        self.u3 = up(chs[1], chs[0], chs[0]); self.u4 = up(chs[0], 0, 64); self.u5 = up(64, 0, 32)
        self.out = nn.Conv2d(32, 4, 3, 1, 1)                        # RGB(3) + α(1)

    def _up(self, blk, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None: x = torch.cat([x, skip], 1)
        return blk(x)

    def forward(self, x):                                          # (B,11,H,W); first 3 = warp
        xn = torch.cat([(x[:, :3] - self.mean) / self.std, x[:, 3:]], 1)
        f1, f2, f3, f4 = self.enc(xn)
        d = self._up(self.u1, f4, f3); d = self._up(self.u2, d, f2); d = self._up(self.u3, d, f1)
        d = self._up(self.u4, d); d = self._up(self.u5, d)
        o = self.out(d)
        return torch.sigmoid(o[:, :3]), torch.sigmoid(o[:, 3:4])
