#!/usr/bin/env python
"""GenCNX2 — generator-v2 aimed at SYNTHESIZING high-frequency skin texture (not transplanting it).

GenCNX (v1) is a deterministic ConvNeXt-V2 encoder + bilinear-upsampling UNet decoder trained with mean-
seeking losses (L1+VGG) and a near-off GAN (adv 0.03). All three force it to regress to smooth mean texture:
  - deterministic decoder  -> cannot invent stochastic detail (pores/stubble)
  - bilinear upsampling     -> smooths by construction
  - mean-seeking objective  -> conditional-mean = blur
GenCNX2 fixes the ARCHITECTURE half (the objective half lives in the training script: strong multi-scale +
HF adversarial, focal-frequency loss, id guard). Same encoder + face-init (so the pretrained priors carry),
only the decoder changes:
  - NoiseInjection after each decoder block (StyleGAN-style) -> a source of stochastic high-freq variation
  - PixelShuffle upsampling instead of bilinear              -> learned, non-smoothing upsample
Encoder is untouched -> nearly identical inference cost (noise = an add; pixelshuffle ~ the conv it replaces).
"""
from __future__ import annotations
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from pyfeat_generator.render._m3.m3_texture import highpass
from pyfeat_generator.render._m3.m3_inpaint_v3 import PatchGAN

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class NoiseInjection(nn.Module):
    """x + per-channel-scaled spatial noise (StyleGAN). weight init 0 -> starts as identity (stable),
    learns how much stochastic detail to inject. THE ingredient that lets a feed-forward net synthesize
    pores/stubble instead of averaging them away."""
    def __init__(self, ch):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x, noise=None):
        if noise is None:
            noise = torch.randn(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
        return x + self.weight * noise


class GenCNX2(nn.Module):
    def __init__(self, variant="convnextv2_tiny", in_ch=11, face_init=True, noise=True):
        super().__init__()
        self.enc = timm.create_model(variant, features_only=True, out_indices=(0, 1, 2, 3), in_chans=in_ch, pretrained=False)
        chs = self.enc.feature_info.channels()                      # tiny → [96,192,384,768]
        if face_init:
            from feat import Detectorv2
            det_sd = dict(Detectorv2(device="cpu").multitask.model.backbone.state_dict())
            stem = self.enc.state_dict()["stem_0.weight"].clone()
            stem[:, :3] = det_sd["stem_0.weight"]; det_sd["stem_0.weight"] = stem
            miss, unexp = self.enc.load_state_dict(det_sd, strict=False)
            torch.set_grad_enabled(True)
            print(f"  [GenCNX2] face-init {variant}: stem {tuple(stem.shape)}, loaded (missing {len(miss)}, unexpected {len(unexp)})")
        self.register_buffer("mean", IMNET_MEAN); self.register_buffer("std", IMNET_STD)
        self.use_noise = noise

        def ups(ic, oc):                                            # learned 2x upsample, ic -> oc (reduce here,
            return nn.Sequential(nn.Conv2d(ic, oc * 4, 3, 1, 1), nn.PixelShuffle(2))  # avoids an oversized conv)

        def blk(ic, sk, oc):
            return nn.Sequential(nn.Conv2d(ic + sk, oc, 3, 1, 1), nn.GroupNorm(8, oc), nn.GELU(),
                                 nn.Conv2d(oc, oc, 3, 1, 1), nn.GroupNorm(8, oc), nn.GELU())

        self.up1, self.b1, self.n1 = ups(chs[3], chs[2]), blk(chs[2], chs[2], chs[2]), NoiseInjection(chs[2])
        self.up2, self.b2, self.n2 = ups(chs[2], chs[1]), blk(chs[1], chs[1], chs[1]), NoiseInjection(chs[1])
        self.up3, self.b3, self.n3 = ups(chs[1], chs[0]), blk(chs[0], chs[0], chs[0]), NoiseInjection(chs[0])
        self.up4, self.b4, self.n4 = ups(chs[0], 64), blk(64, 0, 64), NoiseInjection(64)
        self.up5, self.b5, self.n5 = ups(64, 32), blk(32, 0, 32), NoiseInjection(32)
        self.out = nn.Conv2d(32, 4, 3, 1, 1)                        # RGB(3) + α(1)

    def _stage(self, up, b, n, x, skip=None):
        x = up(x)
        if skip is not None: x = torch.cat([x, skip], 1)
        x = b(x)
        return n(x) if self.use_noise else x

    def forward(self, x):                                          # (B,11,H,W); first 3 = warp
        xn = torch.cat([(x[:, :3] - self.mean) / self.std, x[:, 3:]], 1)
        f1, f2, f3, f4 = self.enc(xn)
        d = self._stage(self.up1, self.b1, self.n1, f4, f3)
        d = self._stage(self.up2, self.b2, self.n2, d, f2)
        d = self._stage(self.up3, self.b3, self.n3, d, f1)
        d = self._stage(self.up4, self.b4, self.n4, d)
        d = self._stage(self.up5, self.b5, self.n5, d)
        o = self.out(d)
        return torch.sigmoid(o[:, :3]), torch.sigmoid(o[:, 3:4])


def _patchgan_feats(net: PatchGAN, rgb, m):
    """Run a PatchGAN block-by-block, returning (logits, [intermediate feature maps]) for feature matching."""
    x = torch.cat([rgb, m], 1); feats = []
    for layer in net.net:
        x = layer(x); feats.append(x)
    return feats[-1], feats[:-1]                                     # last = patch logits; rest = features


class MultiScaleHFDisc(nn.Module):
    """Multi-scale + high-frequency-band PatchGAN. Resolution scales catch coarse realism; the HF-band
    scale (a PatchGAN that sees only highpass(rgb)) SPECIFICALLY polices skin texture — the missing
    pressure that makes the generator synthesize high-freq instead of smoothing. forward -> list of logit
    maps; with feats=True also returns intermediate features (per scale) for the feature-matching loss
    that keeps GAN training stable (a gradient for G even when D is winning)."""
    def __init__(self, scales=2, hf=True, c=48):
        super().__init__()
        self.nets = nn.ModuleList([PatchGAN(c) for _ in range(scales)])
        self.hf_net = PatchGAN(c) if hf else None
        self.scales = scales

    def forward(self, rgb, m, feats=False):
        logits, allfeats = [], []
        xr, xm = rgb, m
        for i, net in enumerate(self.nets):
            lg, ft = _patchgan_feats(net, xr, xm)
            logits.append(lg); allfeats.append(ft)
            if i < self.scales - 1:
                xr = F.avg_pool2d(xr, 2); xm = F.avg_pool2d(xm, 2)
        if self.hf_net is not None:
            lg, ft = _patchgan_feats(self.hf_net, highpass(rgb) + 0.5, m)  # +0.5: center HP band into range
            logits.append(lg); allfeats.append(ft)
        return (logits, allfeats) if feats else logits
