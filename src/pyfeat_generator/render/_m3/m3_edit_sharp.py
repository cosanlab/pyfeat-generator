#!/usr/bin/env python
"""Sharper editing: per-pixel texture sampling (fixes softness AND the color seam).

Instead of per-vertex colors (Gouraud-soft, re-shaded → seam), rasterize the DEFORMED mesh, interpolate
the SOURCE 2D vertex positions per pixel, and grid_sample the SOURCE IMAGE there. Output = actual source
pixels re-positioned by the edit → sharp, and color-matched to the surroundings (seam ≈ just geometric
boundary, handled by a feathered composite). This is image-space texture mapping (no UV map needed).
"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
import kornia
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster on MPS/CPU
from pyfeat_generator.editor import Editor

from pyfeat_generator.render.resources import find_pyfeat_resource
TESS = find_pyfeat_resource("canonical_face_tessellation.json")
V = 468


def render_textured(glctx, vd, sv2d, tri, src, H=256, zscale=4.0, rast=None, pos=None):
    """vd: deformed verts (V,3) chip; sv2d: source verts 2D (V,2)[0,1]; src: (3,H,W) → (img, mask).
    Pass precomputed `rast`+`pos` (1,H,W,4)/(1,V,4) to skip re-rasterizing the same edited mesh."""
    if rast is None:
        x = vd[:, 0] * 2 - 1; y = 1 - vd[:, 1] * 2; z = vd[:, 2] * zscale
        pos = torch.stack([x, y, z, torch.ones_like(x)], 1)[None].contiguous()
        rast, _ = dr.rasterize(glctx, pos, tri, (H, H))
    uv, _ = dr.interpolate(sv2d[None].contiguous(), rast, tri)        # (1,H,W,2) source positions
    col = F.grid_sample(src[None], uv * 2 - 1, align_corners=True).permute(0, 2, 3, 1).contiguous()
    col = dr.antialias(col, rast, pos, tri)                           # (1,H,W,3)
    img = col[0].flip(0).permute(2, 0, 1).clamp(0, 1)                 # (3,H,W)
    mask = (rast[0, :, :, 3] > 0).float().flip(0)
    return img, mask


def composite(face, mask, src, feather=15):
    m = kornia.filters.gaussian_blur2d(mask[None, None], (feather, feather), (feather / 3.0, feather / 3.0))[0]
    return (m * face + (1 - m) * src).clamp(0, 1)


