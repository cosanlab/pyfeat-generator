#!/usr/bin/env python
"""Inpainter v4 — DIVERSE union + bigger model. Fix per-face teeth color (B&W/warm) + flat-teeth detail.

v3 was self-supervised on CelebV-HQ only + tiny (c=48): grey/B&W faces got colored mouths, warm faces got
off-color teeth, and teeth were flat. v4 trains the SAME self-supervised inpainter (mask the mouth interior on
real open-mouth frames, reconstruct + perceptual + adversarial) on the DIVERSE union (CelebV-HQ + Aff-Wild2 +
605k + AMFED + MELD + AFEW) so it learns correct teeth color from the surrounding face context across domains,
and at c=96 for tooth DETAIL. No per-face color hack needed if this works.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_inpaint_v4.py --steps 9000 --amp --wandb
"""
from __future__ import annotations

import argparse, glob, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_inpaint import InpaintUNet, interior_masks, JAWOPEN
from pyfeat_generator.render._m3.m3_inpaint_v2 import random_masks
from pyfeat_generator.render._m3.m3_inpaint_v3 import PatchGAN
from pyfeat_generator.render._m3.m3_refine import VGGPerceptual

FG = "/scratch/ljchang/pyfeat_generator"; CG = "/scratch/ljchang/au_deep"
SOURCES = [(f"{FG}/celebvhq", f"{CG}/chips_v25_celebvhq", 40), (f"{FG}/aff_wild2", f"{CG}/chips_v25_aff_wild2", 47),
           (f"{FG}/605k", f"{CG}/chips_v25_605k", 60), (f"{FG}/amfed", f"{CG}/chips_v25_amfed", 12),
           (f"{FG}/meld", f"{CG}/chips_v25_meld", 9), (f"{FG}/afew_va", f"{CG}/chips_v25_afew_va", 4)]
PER = 5000          # cap jaw-open frames per dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=9000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--adv", type=float, default=0.05); ap.add_argument("--c", type=int, default=96)
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); dev = "cuda"; t0 = time.time(); rng = np.random.default_rng(0)
    run = __import__("wandb").init(project="pyfeat_generator", name="m3_inpaint_v4", config=vars(args)) if args.wandb else None
    if run: import wandb

    mchips, mmesh, gchips = [], [], []
    for fdir, cdir, nlim in SOURCES:
        got = 0
        for c in sorted(glob.glob(fdir + "/chunk_*"))[:nlim]:
            name = c.split("/")[-1]; cf = f"{cdir}/{name}/chips.npy"
            if not os.path.exists(cf): continue
            bs = np.load(c + "/v2_blendshapes.npy"); mesh = np.load(c + "/v2_mesh478.npy"); ok = np.isfinite(mesh).all((1, 2))
            ch = np.load(cf, mmap_mode="r")
            mr = np.where((bs[:, JAWOPEN] > 0.06) & ok)[0]
            if len(mr) and got < PER:
                mr = mr[: PER - got]; mchips.append(np.ascontiguousarray(ch[mr])); mmesh.append(mesh[mr].astype(np.float32)); got += len(mr)
            if sum(len(x) for x in gchips) < 8000:                  # a few general frames per dataset for random-mask training
                gr = np.where(ok)[0]; gr = rng.choice(gr, min(30, len(gr)), replace=False); gchips.append(np.ascontiguousarray(ch[gr]))
        print(f"  [{fdir.split('/')[-1]}] {got} jaw-open frames")
    mchips = torch.tensor(np.concatenate(mchips), device=dev); mmesh = torch.tensor(np.concatenate(mmesh), device=dev)
    gchips = torch.tensor(np.concatenate(gchips), device=dev)
    glctx = dr.RasterizeCudaContext()
    mmasks = torch.cat([interior_masks(glctx, mmesh[i:i + 64]) for i in range(0, len(mmesh), 64)])
    print(f"[data] {len(mchips)} mouth + {len(gchips)} general frames (diverse union), {time.time()-t0:.1f}s")

    G = InpaintUNet(c=args.c).to(dev); D = PatchGAN().to(dev); perc = VGGPerceptual().to(dev)
    optG = torch.optim.AdamW(G.parameters(), lr=args.lr, weight_decay=1e-4)
    optD = torch.optim.AdamW(D.parameters(), lr=args.lr_d, betas=(0.5, 0.9))

    def make_batch(mouth):
        if mouth:
            idx = torch.tensor(rng.integers(0, len(mchips), args.batch), device=dev); img = mchips[idx].float() / 255.0; m = mmasks[idx]
        else:
            idx = torch.tensor(rng.integers(0, len(gchips), args.batch), device=dev); img = gchips[idx].float() / 255.0; m = random_masks(args.batch, 256, dev, rng)
        fill = (img * (1 - m)).sum((2, 3), keepdim=True) / ((1 - m).sum((2, 3), keepdim=True) + 1)
        return img, m, torch.cat([img * (1 - m) + fill * m, m], 1)

    for step in range(args.steps):
        img, m, inp = make_batch(rng.random() < 0.5)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            out = G(inp); comp = img * (1 - m) + out * m
            lossD = F.relu(1 - D(img, m)).mean() + F.relu(1 + D(comp.detach(), m)).mean()
        optD.zero_grad(); lossD.backward(); optD.step()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            l1 = (m * (out - img)).abs().sum() / (m.sum() * 3 + 1); lp = perc(comp.clamp(0, 1), img); ladv = -D(comp, m).mean()
            lossG = l1 + lp + args.adv * ladv
        optG.zero_grad(); lossG.backward(); optG.step()
        if run and (step + 1) % 50 == 0:
            run.log({"G/l1": l1.item(), "G/perc": lp.item(), "G/adv": ladv.item(), "D/loss": lossD.item()}, step=step + 1)
        if (step + 1) % 1500 == 0:
            print(f"  step {step+1:5d}  l1 {l1.item():.4f}  perc {lp.item():.4f}  adv {ladv.item():+.3f}  D {lossD.item():.3f}")

    torch.save(G.state_dict(), "/Storage/Projects/pyfeat_generator/models/inpaint_v4.pt")
    with torch.no_grad():
        rows = []
        for mouth in (True, False):
            img, m, inp = make_batch(mouth); out = G(inp).clamp(0, 1); comp = img * (1 - m) + out * m
            rows.append(torch.cat([torch.cat([img[k], inp[k, :3], comp[k]], 2) for k in range(4)], 1))
        grid = torch.cat(rows, 1).cpu().numpy()
    Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save("/scratch/ljchang/pyfeat_generator/m3_inpaint_v4.png")
    print(f"[saved] models/inpaint_v4.pt (c={args.c}) + m3_inpaint_v4.png\n[time] {time.time()-t0:.1f}s")
    if run: run.log({"eval/grid": wandb.Image(grid.transpose(1, 2, 0))}); run.finish()

if __name__ == "__main__":
    main()
