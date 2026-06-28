#!/usr/bin/env python
"""Sharper editing: per-pixel texture sampling (fixes softness AND the color seam).

Instead of per-vertex colors (Gouraud-soft, re-shaded → seam), rasterize the DEFORMED mesh, interpolate
the SOURCE 2D vertex positions per pixel, and grid_sample the SOURCE IMAGE there. Output = actual source
pixels re-positioned by the edit → sharp, and color-matched to the surroundings (seam ≈ just geometric
boundary, handled by a feathered composite). This is image-space texture mapping (no UV map needed).

    source scripts/nvdiffrast_env.sh && /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_edit_sharp.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
import kornia
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster on MPS/CPU
from pyfeat_generator.editor import Editor

from pyfeat_generator.render.resources import find_pyfeat_resource
OUR = "/scratch/ljchang/pyfeat_generator/celebvhq/chunk_0000"
CHIP = "/scratch/ljchang/au_deep/chips_v25_celebvhq/chunk_0000"
RIG = "/Storage/Projects/pyfeat_generator/models/owned_rig.npz"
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


def main():
    dev = "cuda"
    tri = torch.tensor(np.array(json.load(open(TESS))["triangles"]), dtype=torch.int32, device=dev)
    mesh = np.load(OUR + "/v2_mesh478.npy"); bs = np.load(OUR + "/v2_blendshapes.npy")
    pose = np.load(OUR + "/pose.npy"); chips = np.load(CHIP + "/chips.npy", mmap_mode="r")
    ok = np.isfinite(mesh).all((1, 2))
    i = int(np.argmin(np.where(ok, np.abs(pose[:, :3]).sum(1), 1e9)))
    chip = torch.tensor(chips[i] / 255.0, dtype=torch.float32, device=dev)
    m = mesh[i]; b = bs[i].astype(np.float32)
    sv2d = torch.tensor(m[:V, :2], dtype=torch.float32, device=dev)
    glctx = dr.RasterizeCudaContext()
    ed = Editor(RIG); base = ed.reconstruct(b)

    vs = torch.tensor(m[:V], dtype=torch.float32, device=dev)
    render_src, mask_src = render_textured(glctx, vs, sv2d, tri, chip)    # source re-render (for the delta)

    def head(edit, scale=1.0):
        if not edit:
            return chip                                                  # exact source — no render, no seam
        ve = torch.tensor(m[:V] + scale * (ed.edit(b, blendshapes=edit) - base)[:V], dtype=torch.float32, device=dev)
        render_edit, mask_edit = render_textured(glctx, ve, sv2d, tri, chip)
        m_int = mask_src * mask_edit                                      # apply delta only where BOTH cover
        m_er = 1 - F.max_pool2d((1 - m_int)[None, None], 13, 1, 6)[0, 0]  # erode ~6px → drop the AA/coverage ring
        mf = kornia.filters.gaussian_blur2d(m_er[None, None], (21, 21), (7.0, 7.0))[0]
        return (chip + mf * (render_edit - render_src)).clamp(0, 1)      # delta on real source; seam-ring excluded

    edits = [("source", None),
             ("smile", {"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0}),
             ("jaw open", {"jawOpen": 0.8}),
             ("brow raise", {"browInnerUp": 1.0, "browOuterUpLeft": 0.8, "browOuterUpRight": 0.8}),
             ("frown", {"mouthFrownLeft": 0.8, "mouthFrownRight": 0.8, "browDownLeft": 0.6, "browDownRight": 0.6})]
    panels = [head(e, scale=s) for (_, e), s in zip(edits, [1.0, 1.2, 1.2, 1.2, 1.0])]
    strip = torch.cat(panels, 2).cpu().numpy()
    out = "/scratch/ljchang/pyfeat_generator/m3_edit_sharp.png"
    Image.fromarray((strip.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save(out)
    print(f"[saved] {out}\n  " + " | ".join(n for n, _ in edits))


if __name__ == "__main__":
    main()
