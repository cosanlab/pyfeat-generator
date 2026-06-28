#!/usr/bin/env python
"""Fix the muddy AU->blendshape map with a curated FACS->ARKit correspondence; compare per-AU.

The owned-rig's data-derived A matrix maps many AUs to spurious blendshapes (AU24 lip-press -> eye
blendshapes). Replace it with the standard FACS->ARKit mapping and measure Δself (Detectorv2) for the
muddy path vs the curated path, per AU.

    source scripts/nvdiffrast_env.sh && /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_au_curated.py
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
from pyfeat_generator.editor import Editor
from pyfeat_generator.pyfeat_io import PyFeatExtractor, AU_COLUMNS

# Curated FACS AU -> ARKit blendshape correspondence (standard domain knowledge)
CURATED = {
    "AU01": {"browInnerUp": 1.0},
    "AU02": {"browOuterUpLeft": 1.0, "browOuterUpRight": 1.0},
    "AU04": {"browDownLeft": 1.0, "browDownRight": 1.0},
    "AU05": {"eyeWideLeft": 1.0, "eyeWideRight": 1.0},
    "AU06": {"cheekSquintLeft": 1.0, "cheekSquintRight": 1.0},
    "AU07": {"eyeSquintLeft": 1.0, "eyeSquintRight": 1.0},
    "AU09": {"noseSneerLeft": 1.0, "noseSneerRight": 1.0},
    "AU10": {"mouthUpperUpLeft": 1.0, "mouthUpperUpRight": 1.0},
    "AU11": {"mouthUpperUpLeft": 0.5, "mouthUpperUpRight": 0.5},
    "AU12": {"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0},
    "AU14": {"mouthDimpleLeft": 1.0, "mouthDimpleRight": 1.0},
    "AU15": {"mouthFrownLeft": 1.0, "mouthFrownRight": 1.0},
    "AU17": {"mouthShrugLower": 1.0},
    "AU20": {"mouthStretchLeft": 1.0, "mouthStretchRight": 1.0},
    "AU23": {"mouthPressLeft": 0.7, "mouthPressRight": 0.7, "mouthPucker": 0.4},
    "AU24": {"mouthPressLeft": 1.0, "mouthPressRight": 1.0, "mouthClose": 0.5},
    "AU25": {"jawOpen": 0.35},
    "AU26": {"jawOpen": 1.0},
    "AU28": {"mouthRollLower": 1.0, "mouthRollUpper": 1.0},
    "AU43": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
}
SCALE = 1.5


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

        def render_edit(editkw):
            full = mesh + SCALE * (ed.edit(b, **editkw) - ed.reconstruct(b))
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
            imgs.append(render_edit(dict(aus={au: 3.0}))); tags.append((si, f"muddy:{au}"))
            imgs.append(render_edit(dict(blendshapes={k: v for k, v in CURATED[au].items()}))); tags.append((si, f"cur:{au}"))

    auv = PyFeatExtractor(device=dev).multitask_on_chips((torch.stack(imgs) * 255).round().to(torch.uint8).cpu().numpy())["au"]
    src = {si: k for k, (si, t) in enumerate(tags) if t == "source"}
    def dself(prefix, au):
        i = AU_COLUMNS.index(au); ks = [k for k, (si, t) in enumerate(tags) if t == f"{prefix}:{au}"]
        return float(np.mean([auv[k, i] - auv[src[tags[k][0]], i] for k in ks]))

    print("\n  Curated FACS->ARKit map vs muddy A — Δself (Detectorv2), 5 identities")
    print(f"    {'AU':<6}{'muddy':>8}{'curated':>9}   change")
    fixed = 0
    for au in AU_COLUMNS:
        md, cu = dself("muddy", au), dself("cur", au)
        flag = "  ↑ FIXED" if (cu > 0.05 and cu > md + 0.05) else ("  (ok)" if cu > 0.05 else "  still weak")
        fixed += "FIXED" in flag
        print(f"    {au:<6}{md:>+8.2f}{cu:>+9.2f}{flag}")
    print(f"\n    {fixed} AUs improved by the curated map")


if __name__ == "__main__":
    main()
