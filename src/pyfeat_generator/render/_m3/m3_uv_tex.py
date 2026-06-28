#!/usr/bin/env python
"""Batched UV transform for D18 training: bake source->UV, and sample a UV texture through a mesh.

Batched versions of m3_uv_probe (nvdiffrast rasterizes batches natively). Canonical UV is shared (468 verts).
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_uv_probe import canonical_uv  # front-projection canonical UV (468,2), validated

def _clip(xy01):                                                   # [0,1] image xy -> nvdiffrast clip (B,V,4)
    x = xy01[..., 0] * 2 - 1; y = 1 - xy01[..., 1] * 2
    z = torch.zeros_like(x)
    return torch.stack([x, y, z, torch.ones_like(x)], -1).contiguous()

def bake_uv(glctx, chips, mesh_xy, uv, tri, R=256):
    """Unwrap source chips into UV. chips (B,3,H,W); mesh_xy (B,468,2) [0,1]; uv (468,2). -> tex (B,3,R,R), mask (B,1,R,R)."""
    B = chips.shape[0]
    rast, _ = dr.rasterize(glctx, _clip(uv[None].expand(B, -1, -1)), tri, (R, R))   # verts placed at their UV
    img_xy, _ = dr.interpolate(mesh_xy.contiguous(), rast, tri)                      # (B,R,R,2) live img coords/texel
    grid = img_xy * 2 - 1; grid = torch.stack([grid[..., 0], -grid[..., 1]], -1)
    tex = F.grid_sample(chips, grid, align_corners=False, padding_mode="border")
    mask = (rast[..., 3:] > 0).float().permute(0, 3, 1, 2)
    return tex, mask

def sample_uv(glctx, mesh_xy, uv, tex, tri, H=256):
    """Render a UV texture through a mesh. mesh_xy (B,468,2) edited; uv (468,2); tex (B,C,R,R).
    -> F_sampled (B,C,H,H), cov (B,1,H,H)."""
    B = mesh_xy.shape[0]
    rast, _ = dr.rasterize(glctx, _clip(mesh_xy), tri, (H, H))
    uvp, _ = dr.interpolate(uv[None].expand(B, -1, -1).contiguous(), rast, tri)      # (B,H,H,2) uv/pixel
    grid = uvp * 2 - 1; grid = torch.stack([grid[..., 0], -grid[..., 1]], -1)
    Fs = F.grid_sample(tex, grid, align_corners=False, padding_mode="border")
    cov = (rast[..., 3:] > 0).float().permute(0, 3, 1, 2)
    return Fs, cov
