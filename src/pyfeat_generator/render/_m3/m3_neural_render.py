#!/usr/bin/env python
"""N1: buffer-conditioned neural renderer (M3-C, neural-renderer-plan §2).

refine3d already refines the raw back-projected render (no separate inpaint net) — supervised on the real
target, it implicitly corrects disocclusion. N1's delta is to CONDITION it on the rasterized geometry
buffers — coverage, screen-space normal, and the EXACT disocclusion mask (mouth interior, which we know
from geometry, not predict) — so the net knows WHERE the render is unreliable and must hallucinate. We
train render-only (the refine3d baseline) vs buffer-conditioned head-to-head on identical pairs and report
held-out reconstruction overall AND in the disoccluded region, plus independent ArcFace id-cos.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_neural_render.py --n-chunks 20 --steps 4000 --amp --wandb
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster on MPS/CPU
from pyfeat_generator.render._m3.m3_inpaint import interior_masks

from pyfeat_generator.render.resources import find_pyfeat_resource
TESS = find_pyfeat_resource("canonical_face_tessellation.json")
V = 468


def vertex_normals(v, tri):
    v0, v1, v2 = v[:, tri[:, 0]], v[:, tri[:, 1]], v[:, tri[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)                     # area-weighted face normals
    vn = torch.zeros_like(v)
    for k in range(3):
        vn.index_add_(1, tri[:, k], fn)
    return F.normalize(vn, dim=-1)


def render_buffers(glctx, chipsA, meshA, meshB, tri, H=256, zscale=4.0, rast=None, pos=None, disocc=None):
    """A's texture on B's geometry + geometry buffers → render(3), cover(1), normal(3), disocc(1).
    Pass precomputed `rast`+`pos` (and `disocc`) to skip re-rasterizing meshB — callers that already
    rasterized the same edited mesh (see ExpressionRenderer._rast_mesh) reuse it here."""
    grid = (meshA[:, :V, :2] * 2 - 1)[:, None]
    colors = F.grid_sample(chipsA, grid, align_corners=True)[:, :, 0].permute(0, 2, 1).contiguous()
    vb = meshB[:, :V]
    if rast is None:
        x = vb[..., 0] * 2 - 1; y = 1 - vb[..., 1] * 2; z = vb[..., 2] * zscale
        pos = torch.stack([x, y, z, torch.ones_like(x)], -1).contiguous()
        rast, _ = dr.rasterize(glctx, pos, tri, (H, H))
    col, _ = dr.interpolate(colors, rast, tri); col = dr.antialias(col, rast, pos, tri)
    render = col.flip(1).permute(0, 3, 1, 2).clamp(0, 1)
    cover = (rast[..., 3] > 0).float().flip(1)[:, None]
    vn = vertex_normals(vb, tri).contiguous()
    nrm, _ = dr.interpolate(vn, rast, tri)
    normal = F.normalize(nrm.flip(1).permute(0, 3, 1, 2), dim=1) * cover
    if disocc is None:
        disocc = interior_masks(glctx, meshB, H=H)                 # exact mouth-interior disocclusion mask
    return render, cover, normal, disocc
