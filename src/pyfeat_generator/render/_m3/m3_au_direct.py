#!/usr/bin/env python
"""Best-of pass: muddy A vs curated blendshapes vs DIRECT AU->mesh, per AU (Detectorv2 Δself).

Tests the user's question — use AU directly instead of routing through blendshapes. The owned-rig A
(AU->bs) is the ill-posed inverse of bs->au (muddy). py-feat's au_to_mesh_pls is a forward AU->mesh
map (coef[:20] @ d_au = mesh delta), no inversion. Procrustes-align the canonical delta to each source
mesh, render, measure. Keep the validated winner per AU.

    source scripts/nvdiffrast_env.sh && /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_au_direct.py
"""
from __future__ import annotations

import json, sys
import numpy as np
import torch
import torch.nn.functional as F
import kornia
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_edit_sharp import render_textured, V, TESS
from pyfeat_generator.render._m3.m3_edit_gallery import pick_sources, OUR, CHIP, RIG
from pyfeat_generator.render._m3.m3_inpaint import InpaintUNet, interior_masks
from pyfeat_generator.render._m3.m3_au_curated import CURATED
from pyfeat_generator.editor import Editor
from pyfeat_generator.pyfeat_io import PyFeatExtractor, AU_COLUMNS

from pyfeat_generator.render.resources import find_pyfeat_resource
SCALE = 1.5


# COEF_AU / MEAN_CANON come from py-feat's au_to_mesh PLS. Loaded lazily (PEP 562) so
# importing this module for `umeyama` alone (the live MPS composite path) does NOT require
# the v2 npz to be present — only the AU-direct scripts that use them trigger the load.
_AM = None


def __getattr__(name):
    global _AM
    if name in ("COEF_AU", "MEAN_CANON"):
        if _AM is None:
            _AM = np.load(find_pyfeat_resource("au_to_mesh_pls_v2.npz"))
        if name == "COEF_AU":
            return _AM["coef"][:20].astype(np.float32)            # (20,1434) AU -> mesh(478*3)
        return _AM["mean_aligned_mesh"].astype(np.float32)        # (478,3)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def umeyama(X, Y):
    """align X->Y: return s,R such that Y ~ s*(X@R.T)+t (apply to a delta: s*delta@R.T)."""
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    S = (Yc.T @ Xc) / len(X)
    U, D, Vt = np.linalg.svd(S)
    d = np.sign(np.linalg.det(U @ Vt)); Dm = np.diag([1, 1, d])
    R = U @ Dm @ Vt
    s = (D * np.array([1, 1, d])).sum() / (Xc ** 2).sum() * len(X)
    return s, R


def main():
    dev = "cuda"
    tri = torch.tensor(np.array(json.load(open(TESS))["triangles"]), dtype=torch.int32, device=dev)
    glctx = dr.RasterizeCudaContext(); ed = Editor(RIG)
    net = InpaintUNet().to(dev); net.load_state_dict(torch.load("models/inpaint.pt", map_location=dev)); net.eval()
    sources = pick_sources(n_chunks=8, k=5)

    imgs, tags = [], []
    for si, (name, r) in enumerate(sources):
        mesh = np.load(f"{OUR}/{name}/v2_mesh478.npy")[r]; b = np.load(f"{OUR}/{name}/v2_blendshapes.npy")[r].astype(np.float32)
        chip = torch.tensor(np.load(f"{CHIP}/{name}/chips.npy")[r] / 255.0, dtype=torch.float32, device=dev)
        sv2d = torch.tensor(mesh[:V, :2], dtype=torch.float32, device=dev)
        rs, ms = render_textured(glctx, torch.tensor(mesh[:V], dtype=torch.float32, device=dev), sv2d, tri, chip)
        s_u, R_u = umeyama(MEAN_CANON, mesh[:478])                 # canonical -> this source frame

        def render_full(full):
            re, me = render_textured(glctx, torch.tensor(full[:V], dtype=torch.float32, device=dev), sv2d, tri, chip)
            im = interior_masks(glctx, torch.tensor(full[None], dtype=torch.float32, device=dev))[0]
            if float(im.sum()) > 150:
                fill = (re * (1 - im)).sum((1, 2), keepdim=True) / ((1 - im).sum((1, 2), keepdim=True) + 1)
                with torch.no_grad():
                    out = net(torch.cat([re * (1 - im) + fill * im, im], 0)[None]).clamp(0, 1)[0]
                re = re * (1 - im) + out * im
            m = 1 - F.max_pool2d((1 - ms * me)[None, None], 13, 1, 6)[0, 0]
            m = kornia.filters.gaussian_blur2d(m[None, None], (21, 21), (7.0, 7.0))[0]
            return (chip + m * (re - rs)).clamp(0, 1)

        imgs.append(chip); tags.append((si, "source"))
        for au in AU_COLUMNS:
            muddy = mesh + SCALE * (ed.edit(b, aus={au: 3.0}) - ed.reconstruct(b))
            cur = mesh + SCALE * (ed.edit(b, blendshapes=dict(CURATED[au])) - ed.reconstruct(b))
            d_au = np.zeros(20, np.float32); d_au[AU_COLUMNS.index(au)] = 3.0
            delta_canon = (d_au @ COEF_AU).reshape(478, 3)
            delta_chip = s_u * (delta_canon @ R_u.T)               # canonical delta -> chip frame
            direct = mesh.copy(); direct[:478] += SCALE * delta_chip
            for tag, full in [("muddy", muddy), ("cur", cur), ("direct", direct)]:
                imgs.append(render_full(full)); tags.append((si, f"{tag}:{au}"))

    auv = PyFeatExtractor(device=dev).multitask_on_chips((torch.stack(imgs) * 255).round().to(torch.uint8).cpu().numpy())["au"]
    src = {si: k for k, (si, t) in enumerate(tags) if t == "source"}
    def dself(tag, au):
        i = AU_COLUMNS.index(au); ks = [k for k, (si, t) in enumerate(tags) if t == f"{tag}:{au}"]
        return float(np.mean([auv[k, i] - auv[src[tags[k][0]], i] for k in ks]))

    print("\n  BEST-OF: muddy A vs curated bs vs DIRECT AU->mesh — Δself (Detectorv2), 5 identities")
    print(f"    {'AU':<6}{'muddy':>7}{'curated':>8}{'direct':>8}   winner")
    palette = 0
    for au in AU_COLUMNS:
        v = {"muddy": dself("muddy", au), "curated": dself("cur", au), "direct": dself("direct", au)}
        win = max(v, key=v.get); best = v[win]
        ok = best > 0.05; palette += ok
        print(f"    {au:<6}{v['muddy']:>+7.2f}{v['curated']:>+8.2f}{v['direct']:>+8.2f}   {win} {best:+.2f}{'' if ok else '  (weak)'}")
    print(f"\n    best-of palette (Detectorv2>0.05): {palette}/20 AUs")


if __name__ == "__main__":
    main()
