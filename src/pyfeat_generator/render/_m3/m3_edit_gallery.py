#!/usr/bin/env python
"""Multi-identity showcase: does the editor generalize across faces? (and on cleaner-lit frames)

Picks well-lit, frontal frames from distinct identities, applies the same edits to each via the
per-pixel difference-composite pipeline (sharp + seam-free). Grid: rows = identities,
cols = source | smile | jaw-open | brow-raise.

    source scripts/nvdiffrast_env.sh && /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_edit_gallery.py
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
import kornia
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_edit_sharp import render_textured, V, TESS
from pyfeat_generator.editor import Editor

OUR = "/scratch/ljchang/pyfeat_generator/celebvhq"
CHIP = "/scratch/ljchang/au_deep/chips_v25_celebvhq"
RIG = "/Storage/Projects/pyfeat_generator/models/owned_rig.npz"


def pick_sources(n_chunks, k):
    """Distinct-identity frames scored by frontal pose + good brightness."""
    cands = []
    for c in sorted(glob.glob(OUR + "/chunk_*"))[:n_chunks]:
        name = c.split("/")[-1]
        pose = np.load(c + "/pose.npy"); subj = np.load(c + "/subject.npy"); mesh = np.load(c + "/v2_mesh478.npy")
        chips = np.load(f"{CHIP}/{name}/chips.npy", mmap_mode="r")
        ok = np.isfinite(mesh).all((1, 2)) & np.isfinite(pose).all(1)
        bright = chips.mean(axis=(1, 2, 3)) / 255.0
        score = -2.0 * np.abs(pose[:, :3]).sum(1) - 4.0 * np.abs(bright - 0.5)
        score[~ok] = -1e9
        for r in np.argsort(-score)[:30]:
            cands.append((float(score[r]), name, int(r), str(subj[r])))
    cands.sort(key=lambda x: -x[0])
    picked, seen = [], set()
    for sc, name, r, s in cands:
        if s in seen:
            continue
        seen.add(s); picked.append((name, r))
        if len(picked) >= k:
            break
    return picked


def main():
    dev = "cuda"
    tri = torch.tensor(np.array(json.load(open(TESS))["triangles"]), dtype=torch.int32, device=dev)
    glctx = dr.RasterizeCudaContext()
    ed = Editor(RIG)
    EDITS = [("source", None, 1.0),
             ("smile", {"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0}, 1.2),
             ("jaw open", {"jawOpen": 0.8}, 1.2),
             ("brow raise", {"browInnerUp": 1.0, "browOuterUpLeft": 0.8, "browOuterUpRight": 0.8}, 1.2)]

    sources = pick_sources(n_chunks=10, k=4)
    print(f"[gallery] {len(sources)} identities:", [s for s in sources])
    rows = []
    for name, r in sources:
        mesh = np.load(f"{OUR}/{name}/v2_mesh478.npy")[r]; b = np.load(f"{OUR}/{name}/v2_blendshapes.npy")[r].astype(np.float32)
        chip = torch.tensor(np.load(f"{CHIP}/{name}/chips.npy")[r] / 255.0, dtype=torch.float32, device=dev)
        sv2d = torch.tensor(mesh[:V, :2], dtype=torch.float32, device=dev)
        base = ed.reconstruct(b)
        render_src, mask_src = render_textured(glctx, torch.tensor(mesh[:V], dtype=torch.float32, device=dev), sv2d, tri, chip)
        panels = []
        for _, edit, scale in EDITS:
            if edit is None:
                panels.append(chip); continue
            ve = torch.tensor(mesh[:V] + scale * (ed.edit(b, blendshapes=edit) - base)[:V], dtype=torch.float32, device=dev)
            re, me = render_textured(glctx, ve, sv2d, tri, chip)
            m_int = mask_src * me
            m_er = 1 - F.max_pool2d((1 - m_int)[None, None], 13, 1, 6)[0, 0]
            mf = kornia.filters.gaussian_blur2d(m_er[None, None], (21, 21), (7.0, 7.0))[0]
            panels.append((chip + mf * (re - render_src)).clamp(0, 1))
        rows.append(torch.cat(panels, 2))
    grid = torch.cat(rows, 1).cpu().numpy()
    out = "/scratch/ljchang/pyfeat_generator/m3_edit_gallery.png"
    Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save(out)
    print(f"[saved] {out}\n  rows = identities, cols = " + " | ".join(n for n, _, _ in EDITS))


if __name__ == "__main__":
    main()
