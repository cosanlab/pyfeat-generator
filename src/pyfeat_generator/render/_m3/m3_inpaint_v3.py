#!/usr/bin/env python
"""Inpainter v3 — adds an adversarial loss for teeth/sclera realism (spec §12).

v2 (L1 + VGG perceptual) reconstructs the masked region but the fill is soft/crude — exactly the documented
disocclusion artifact (blurry teeth, washed sclera). §12's fix is an adversarial term: a PatchGAN judges the
inpainted region for realism, pushing sharp plausible structure that L1 (which regresses to the mean) can't.
Same self-supervised setup as v2 (mouth-interior + random masks on real frames); reconstruction stays the
PRIMARY signal (small λ_adv), adversarial is the realism regularizer.

Deliberately NOT trained on ArcFace identity: that is the benchmark's INDEPENDENT metric (m3_inpaint_bench),
so training on it would break §7 independence. v3 must hold/raise id-cos while improving perceptual realism.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_inpaint_v3.py --steps 6000 --amp --wandb
"""
from __future__ import annotations

import argparse, glob, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_inpaint import InpaintUNet, interior_masks, OUR, CHIP, JAWOPEN
from pyfeat_generator.render._m3.m3_inpaint_v2 import random_masks
from pyfeat_generator.render._m3.m3_refine import VGGPerceptual


class PatchGAN(nn.Module):
    """Small PatchGAN — RGB + mask → patch realism logits (hinge GAN)."""
    def __init__(self, c=48):
        super().__init__()
        def blk(i, o, s): return nn.Sequential(nn.Conv2d(i, o, 4, s, 1), nn.GroupNorm(8, o), nn.LeakyReLU(0.2, True))
        self.net = nn.Sequential(
            nn.Conv2d(4, c, 4, 2, 1), nn.LeakyReLU(0.2, True),       # 256→128
            blk(c, c * 2, 2),                                        # 128→64
            blk(c * 2, c * 4, 2),                                    # 64→32
            blk(c * 4, c * 4, 1),
            nn.Conv2d(c * 4, 1, 4, 1, 1))                            # patch logits

    def forward(self, rgb, m):
        return self.net(torch.cat([rgb, m], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--adv", type=float, default=0.05); ap.add_argument("--amp", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); dev = "cuda"; t0 = time.time(); rng = np.random.default_rng(0)
    run = __import__("wandb").init(project="pyfeat_generator", name="m3_inpaint_v3", config=vars(args)) if args.wandb else None
    if run: import wandb

    chunks = sorted(glob.glob(OUR + "/chunk_*"))
    mchips, mmesh, gchips = [], [], []
    for c in chunks[:-20]:                                           # train split (tail 20 chunks held out for bench)
        name = c.split("/")[-1]
        bs = np.load(c + "/v2_blendshapes.npy"); mesh = np.load(c + "/v2_mesh478.npy"); ok = np.isfinite(mesh).all((1, 2))
        ch = np.load(f"{CHIP}/{name}/chips.npy", mmap_mode="r")
        mr = np.where((bs[:, JAWOPEN] > 0.1) & ok)[0]
        if len(mr): mchips.append(np.ascontiguousarray(ch[mr])); mmesh.append(mesh[mr].astype(np.float32))
        if sum(len(x) for x in gchips) < 6000:
            gr = np.where(ok)[0]; gr = rng.choice(gr, min(40, len(gr)), replace=False)
            gchips.append(np.ascontiguousarray(ch[gr]))
    mchips = torch.tensor(np.concatenate(mchips), device=dev); mmesh = torch.tensor(np.concatenate(mmesh), device=dev)
    gchips = torch.tensor(np.concatenate(gchips), device=dev)
    glctx = dr.RasterizeCudaContext()
    mmasks = torch.cat([interior_masks(glctx, mmesh[i:i + 64]) for i in range(0, len(mmesh), 64)])
    print(f"[data] {len(mchips)} mouth + {len(gchips)} general frames, {time.time()-t0:.1f}s")

    G = InpaintUNet().to(dev); D = PatchGAN().to(dev); perc = VGGPerceptual().to(dev)
    optG = torch.optim.AdamW(G.parameters(), lr=args.lr, weight_decay=1e-4)
    optD = torch.optim.AdamW(D.parameters(), lr=args.lr_d, betas=(0.5, 0.9))

    def make_batch(mouth):
        if mouth:
            idx = torch.tensor(rng.integers(0, len(mchips), args.batch), device=dev)
            img = mchips[idx].float() / 255.0; m = mmasks[idx]
        else:
            idx = torch.tensor(rng.integers(0, len(gchips), args.batch), device=dev)
            img = gchips[idx].float() / 255.0; m = random_masks(args.batch, 256, dev, rng)
        fill = (img * (1 - m)).sum((2, 3), keepdim=True) / ((1 - m).sum((2, 3), keepdim=True) + 1)
        return img, m, torch.cat([img * (1 - m) + fill * m, m], 1)

    for step in range(args.steps):
        img, m, inp = make_batch(rng.random() < 0.5)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            out = G(inp); comp = img * (1 - m) + out * m
            # ---- D step: hinge, real vs composite (detached) ----
            dr_ = D(img, m); df = D(comp.detach(), m)
            lossD = F.relu(1 - dr_).mean() + F.relu(1 + df).mean()
        optD.zero_grad(); lossD.backward(); optD.step()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            # ---- G step: reconstruction (primary) + perceptual + adversarial ----
            l1 = (m * (out - img)).abs().sum() / (m.sum() * 3 + 1)
            lp = perc(comp.clamp(0, 1), img)
            ladv = -D(comp, m).mean()
            lossG = l1 + lp + args.adv * ladv
        optG.zero_grad(); lossG.backward(); optG.step()
        if run and (step + 1) % 50 == 0:
            run.log({"G/l1": l1.item(), "G/perc": lp.item(), "G/adv": ladv.item(), "D/loss": lossD.item()}, step=step + 1)
        if (step + 1) % 1000 == 0:
            print(f"  step {step+1:5d}  l1 {l1.item():.4f}  perc {lp.item():.4f}  adv {ladv.item():+.3f}  D {lossD.item():.3f}")

    torch.save(G.state_dict(), "/Storage/Projects/pyfeat_generator/models/inpaint_v3.pt")
    with torch.no_grad():
        rows = []
        for mouth in (True, False):
            img, m, inp = make_batch(mouth); out = G(inp).clamp(0, 1); comp = img * (1 - m) + out * m
            rows.append(torch.cat([torch.cat([img[k], inp[k, :3], comp[k]], 2) for k in range(4)], 1))
        grid = torch.cat(rows, 1).cpu().numpy()
    Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save(
        "/scratch/ljchang/pyfeat_generator/m3_inpaint_v3.png")
    print(f"[saved] models/inpaint_v3.pt + m3_inpaint_v3.png\n[time] {time.time()-t0:.1f}s")
    if run: run.log({"eval/grid": wandb.Image(grid.transpose(1, 2, 0))}); run.finish()


if __name__ == "__main__":
    main()
