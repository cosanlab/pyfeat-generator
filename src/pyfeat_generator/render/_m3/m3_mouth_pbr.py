#!/usr/bin/env python
"""Improved procedural mouth interior: tooth definition + gum line + ambient-occlusion + lighting-match.

The field-standard teeth proxy (FLAME jaw-teeth, Ivoclar) isn't flat color — it's a shaded model. This
upgrades the geometry-fan mouth_interior with the cheap realism cues the teeth research identified:
  - TOOTH DEFINITION: vertical seams across the teeth band (individual teeth, not a solid white bar)
  - GUM LINE: a pink band between the upper lip and the teeth
  - AMBIENT OCCLUSION: darken toward the cavity center/back and the mouth corners
  - LIGHTING-MATCH: scale interior brightness to the local face luminance (no pure-white teeth on a dim face)
Deterministic, real-time, no learned net, no external asset (stays redistributable).
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_mouth_interior import RING, UPPER

TEETH = torch.tensor([0.92, 0.90, 0.86]); GUM = torch.tensor([0.62, 0.34, 0.34])
DARK = torch.tensor([0.06, 0.03, 0.03]);  TONGUE = torch.tensor([0.50, 0.20, 0.20])
NTEETH = 8.0

def mouth_interior_pbr(glctx, verts, face_lum=None, H=256, zscale=4.0):
    """verts (>=478,3) chip coords -> (interior_rgb (3,H,W), mask (1,H,W)). face_lum: scalar local face
    luminance for lighting-match (default 0.5 = no change)."""
    dev = verts.device
    rv = verts[RING]; cen = rv.mean(0, keepdim=True); vv = torch.cat([rv, cen], 0)
    Rn = len(RING)
    tri = torch.tensor([[Rn, i, (i + 1) % Rn] for i in range(Rn)], dtype=torch.int32, device=dev)
    up = torch.tensor([[1.0 if r in UPPER else (0.5 if r in (78, 308) else 0.0)] for r in RING] + [[0.3]],
                      dtype=torch.float32, device=dev)
    x = vv[:, 0] * 2 - 1; y = 1 - vv[:, 1] * 2; z = vv[:, 2] * zscale
    pos = torch.stack([x, y, z, torch.ones_like(x)], 1)[None].contiguous()
    rast, _ = dr.rasterize(glctx, pos, tri, (H, H))
    u = dr.interpolate(up[None].contiguous(), rast, tri)[0][0, :, :, 0].flip(0)     # upperness (0 bottom..1 top)
    mask = (rast[0, :, :, 3] > 0).float().flip(0)

    # per-pixel horizontal/vertical position within the mouth bbox (for tooth seams + corner AO)
    ys, xs = torch.where(mask > 0.5)
    if len(xs) < 10:
        return torch.zeros(3, H, H, device=dev), mask
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    gx = torch.arange(H, device=dev)[None, :].expand(H, H)
    gy = torch.arange(H, device=dev)[:, None].expand(H, H)
    hx = ((gx - x0) / (x1 - x0 + 1)).clamp(0, 1)                                     # 0..1 across the mouth
    hc = (2 * hx - 1).abs()                                                          # 0 center .. 1 corners

    def sstep(a, b, t): return ((t - a) / (b - a)).clamp(0, 1)
    teeth = sstep(0.50, 0.62, u) * (1 - sstep(0.80, 0.92, u))                        # teeth band (below gum, above cavity)
    gum = sstep(0.80, 0.92, u)                                                       # gum line near upper lip
    tongue = (1 - sstep(0.10, 0.22, u)) * sstep(0.0, 0.05, u + 0)                    # tongue at the very bottom
    cavity = (1 - teeth - gum - tongue).clamp(0, 1)

    seams = 0.55 + 0.45 * (torch.sin(hx * 3.14159 * NTEETH).abs() ** 0.4)            # tooth seams (dark gaps)
    ao_corner = 1 - 0.5 * hc ** 2                                                    # darker toward corners
    ao_cavity = 0.4 + 0.6 * u.clamp(0, 1)                                            # cavity darker toward the back/bottom
    col = (teeth[..., None] * TEETH.to(dev) * (seams * ao_corner)[..., None]
           + gum[..., None] * GUM.to(dev) * ao_corner[..., None]
           + tongue[..., None] * TONGUE.to(dev)
           + cavity[..., None] * DARK.to(dev) * ao_cavity[..., None])
    lum = 0.5 if face_lum is None else float(face_lum)
    col = (col * (lum / 0.5)).clamp(0, 1)                                            # lighting-match to the face
    return col.permute(2, 0, 1), mask                                               # (3,H,W), (H,W)
