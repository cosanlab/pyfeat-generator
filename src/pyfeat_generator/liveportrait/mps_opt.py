"""Exact rewrites that make LivePortrait's warping module fast on Apple MPS.

On MPS the 7x7x7 `mask` Conv3d of the dense-motion network dominates the whole pipeline
(66 ms in fp16, 441 ms in fp32 on an M5 Max). A Conv3d with stride 1 and 'same' padding equals
the sum over its depth taps of a Conv2d applied with depth folded into the batch — same
weights, same result up to float error — and that form runs in ~5 ms. BatchNorm layers that
directly follow a conv are folded into it.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv3dTaps(nn.Module):
    """Conv3d (stride 1, odd kernel, 'same' padding) as kD Conv2d calls, depth folded into batch."""

    def __init__(self, conv: nn.Conv3d):
        super().__init__()
        self.kd = conv.kernel_size[0]
        self.pd = conv.padding[0]
        self.p2 = tuple(conv.padding[1:])
        self.weight = nn.Parameter(conv.weight.detach().clone(), requires_grad=False)
        self.bias = nn.Parameter(conv.bias.detach().clone(), requires_grad=False)

    def forward(self, x):
        n, c, d, h, w = x.shape
        xp = F.pad(x, (0, 0, 0, 0, self.pd, self.pd))
        out = None
        for k in range(self.kd):
            xs = xp[:, :, k:k + d].transpose(1, 2).reshape(n * d, c, h, w)
            y = F.conv2d(xs, self.weight[:, :, k], None, padding=self.p2)
            out = y if out is None else out + y
        out = out + self.bias.view(1, -1, 1, 1)
        return out.reshape(n, d, -1, h, w).transpose(1, 2).contiguous()


def _fold_bn(conv, bn) -> None:
    w = conv.weight.detach().cpu().double()
    b = conv.bias.detach().cpu().double()
    s = bn.weight.detach().cpu().double() / torch.sqrt(bn.running_var.detach().cpu().double() + bn.eps)
    conv.weight.data = (w * s.view(-1, *[1] * (w.dim() - 1))).float().to(conv.weight.device)
    conv.bias.data = ((b - bn.running_mean.detach().cpu().double()) * s
                      + bn.bias.detach().cpu().double()).float().to(conv.bias.device)


def optimize_warping_for_mps(warping_module, half: bool = True):
    """Return an optimized deep copy of LivePortrait's WarpingNetwork (the original is untouched)."""
    wm = copy.deepcopy(warping_module).eval()
    dm = wm.dense_motion_network
    pairs = [(dm, "compress", "norm"), (dm.hourglass.decoder, "conv", "norm"), (wm.third, "conv", "norm")]
    pairs += [(b, "conv", "norm") for b in
              list(dm.hourglass.encoder.down_blocks) + list(dm.hourglass.decoder.up_blocks)]
    for parent, conv_name, norm_name in pairs:
        _fold_bn(getattr(parent, conv_name), getattr(parent, norm_name))
        setattr(parent, norm_name, nn.Identity())
    dm.mask = Conv3dTaps(dm.mask).to(next(wm.parameters()).device)
    for p in wm.parameters():
        p.requires_grad_(False)
    return wm.half() if half else wm
