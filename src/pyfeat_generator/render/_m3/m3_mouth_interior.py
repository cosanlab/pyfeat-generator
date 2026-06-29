#!/usr/bin/env python
"""Fix the mouth disocclusion: synthesize a mouth interior (teeth + dark cavity) for open-mouth edits.

The jaw-open failure is disocclusion — the opening has no source pixels, so lip texture stretches in.
Here we render the inner-lip ring of the EDITED mesh as a small fan, fill it with a synthetic interior
(teeth band near the upper lip, dark cavity below), and paint it into the opening before compositing.
Self-gating: the inner-ring polygon is a thin sliver when closed, a real region when open.

    source scripts/nvdiffrast_env.sh && /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_mouth_interior.py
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
from pyfeat_generator.render._m3.m3_edit_sharp import render_textured, V, TESS

# inner mouth ring in perimeter order (left corner → upper → right corner → lower → back)
RING = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
UPPER = {191, 80, 81, 82, 13, 312, 311, 310, 415}
TEETH = torch.tensor([0.86, 0.83, 0.78]); DARK = torch.tensor([0.10, 0.05, 0.05]); TONGUE = torch.tensor([0.45, 0.16, 0.16])


def mouth_interior(glctx, verts, H=256, zscale=4.0):
    """verts: edited mesh (>=478,3) chip coords → (interior_rgb (3,H,W), mask (H,W))."""
    dev = verts.device
    rv = verts[RING]                                            # (R,3)
    cen = rv.mean(0, keepdim=True)
    vv = torch.cat([rv, cen], 0)                               # + centroid vertex
    ci = len(RING)
    tri = torch.tensor([[ci, i, (i + 1) % len(RING)] for i in range(len(RING))], dtype=torch.int32, device=dev)
    up = torch.tensor([[1.0 if r in UPPER else (0.5 if r in (78, 308) else 0.0)] for r in RING] + [[0.3]],
                      dtype=torch.float32, device=dev)          # "upperness" → teeth vs cavity
    x = vv[:, 0] * 2 - 1; y = 1 - vv[:, 1] * 2; z = vv[:, 2] * zscale
    pos = torch.stack([x, y, z, torch.ones_like(x)], 1)[None].contiguous()
    rast, _ = dr.rasterize(glctx, pos, tri, (H, H))
    u, _ = dr.interpolate(up[None].contiguous(), rast, tri)    # (1,H,W,1)
    u = u[0, :, :, 0].flip(0); mask = (rast[0, :, :, 3] > 0).float().flip(0)
    teeth = (u > 0.62).float()[..., None]; tongue = (u < 0.12).float()[..., None]
    col = (DARK.to(dev) * (1 - teeth - tongue) + TEETH.to(dev) * teeth + TONGUE.to(dev) * tongue)  # (H,W,3)
    return col.permute(2, 0, 1), mask


def edit_img(glctx, tri, mesh, b, chip, ed, edit, scale, render_src, mask_src, sv2d, interior=True):
    dev = chip.device
    full = mesh + scale * (ed.edit(b, blendshapes=edit) - ed.reconstruct(b))     # all 478 verts
    ve = torch.tensor(full[:V], dtype=torch.float32, device=dev)
    re, me = render_textured(glctx, ve, sv2d, tri, chip)
    if interior:
        icol, imask = mouth_interior(glctx, torch.tensor(full, dtype=torch.float32, device=dev))
        imask = kornia.filters.gaussian_blur2d(imask[None, None], (5, 5), (1.5, 1.5))[0, 0]   # soft edge
        re = imask * icol + (1 - imask) * re                                     # paint interior into opening
    m = 1 - F.max_pool2d((1 - mask_src * me)[None, None], 13, 1, 6)[0, 0]
    m = kornia.filters.gaussian_blur2d(m[None, None], (21, 21), (7.0, 7.0))[0]
    return (chip + m * (re - render_src)).clamp(0, 1)


def main():
    from pyfeat_generator.render._m3.m3_edit_gallery import pick_sources, OUR, CHIP, RIG  # noqa: F401
    from pyfeat_generator.editor import Editor
    from pyfeat_generator.pyfeat_io import PyFeatExtractor, AU_COLUMNS
    dev = "cuda"
    tri = torch.tensor(np.array(json.load(open(TESS))["triangles"]), dtype=torch.int32, device=dev)
    glctx = dr.RasterizeCudaContext(); ed = Editor(RIG)
    sources = pick_sources(n_chunks=8, k=4)
    EDIT = {"jawOpen": 0.9}; TARGET = "AU26"; SCALE = 2.5

    imgs, tags = [], []
    for name, r in sources:
        mesh = np.load(f"{OUR}/{name}/v2_mesh478.npy")[r]; b = np.load(f"{OUR}/{name}/v2_blendshapes.npy")[r].astype(np.float32)
        chip = torch.tensor(np.load(f"{CHIP}/{name}/chips.npy")[r] / 255.0, dtype=torch.float32, device=dev)
        sv2d = torch.tensor(mesh[:V, :2], dtype=torch.float32, device=dev)
        rs, ms = render_textured(glctx, torch.tensor(mesh[:V], dtype=torch.float32, device=dev), sv2d, tri, chip)
        imgs += [chip,
                 edit_img(glctx, tri, mesh, b, chip, ed, EDIT, SCALE, rs, ms, sv2d, interior=False),
                 edit_img(glctx, tri, mesh, b, chip, ed, EDIT, SCALE, rs, ms, sv2d, interior=True)]
        tags += ["src", "no-interior", "interior"]

    det = PyFeatExtractor(device=dev)
    feats = det.multitask_on_chips((torch.stack(imgs) * 255).round().to(torch.uint8).cpu().numpy())
    au = feats["au"]; idg = feats["identity"]; ti = {a: i for i, a in enumerate(AU_COLUMNS)}[TARGET]
    def cos(a, c): return float(a @ c / (np.linalg.norm(a) * np.linalg.norm(c) + 1e-8))
    print(f"\n  jaw-open scale {SCALE}  (target {TARGET}):")
    for variant in ("no-interior", "interior"):
        d, ids = [], []
        for k, t in enumerate(tags):
            if t != variant: continue
            s = k - tags[k::-1].index("src")            # nearest preceding src
            d.append(au[k, ti] - au[s, ti]); ids.append(cos(idg[k], idg[s]))
        print(f"    {variant:<12}  Δ{TARGET} {np.mean(d):>+7.3f}   identity {np.mean(ids):>6.3f}")

    # zoom: src | no-interior | interior  for each identity
    rows = []
    for i in range(len(sources)):
        crops = [np.array((imgs[i * 3 + j].cpu() * 255).to(torch.uint8)).transpose(1, 2, 0)[150:230, 80:190] for j in range(3)]
        rows.append(np.concatenate(crops, 1))
    strip = np.concatenate(rows, 0)
    Image.fromarray(strip).resize((strip.shape[1] * 3, strip.shape[0] * 3), Image.NEAREST).save(
        "/scratch/ljchang/pyfeat_generator/m3_mouth_interior.png")
    print("  [saved] m3_mouth_interior.png  (cols: source | no-interior | with-interior)")


if __name__ == "__main__":
    main()
