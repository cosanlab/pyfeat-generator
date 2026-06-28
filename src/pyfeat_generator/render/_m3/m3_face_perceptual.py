#!/usr/bin/env python
"""FacePerceptual — perceptual loss using the Detectorv2 FACE-pretrained ConvNeXt-V2 backbone (not ImageNet VGG).

VGG perceptual judges generic-object features; for faces we have a far better judge: the Detectorv2 ConvNeXt-V2
backbone, pretrained on faces (mesh/blendshape/AU distillation) over the whole diverse corpus. Matching its
multi-scale features penalizes facially-relevant differences (teeth, folds, expression, structure) — a much
more aligned realism signal for inpainting/synthesis. Frozen; input prepped like Detectorv2 (224 + ImageNet norm).
"""
from __future__ import annotations

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
class FacePerceptual(nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()
        from feat import Detectorv2
        det_bb = Detectorv2(device="cpu").multitask.model.backbone          # face-pretrained convnextv2_tiny weights
        self.net = timm.create_model("convnextv2_tiny", features_only=True, out_indices=(0, 1, 2, 3), pretrained=False)
        self.net.load_state_dict(det_bb.state_dict())                        # loads cleanly (verified missing/unexpected=0)
        self.net.eval()
        for p in self.net.parameters(): p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(device)
        torch.set_grad_enabled(True)        # Detectorv2 init disables global autograd (py-feat gotcha) — restore it

    def _prep(self, x):                                                      # [0,1] (B,3,H,W) → 224 ImageNet-norm
        x = F.interpolate(x, 224, mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, pred, target):
        fp = self.net(self._prep(pred)); ft = self.net(self._prep(target.detach()))
        return sum(F.l1_loss(a, b) for a, b in zip(fp, ft)) / len(fp)
