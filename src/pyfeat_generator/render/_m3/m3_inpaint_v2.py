#!/usr/bin/env python
"""Unified inpainter v2 — mouth interior + general face fill (one net, any mask).

Extends the mouth-only inpainter to ALL disocclusion by mixing two self-supervised mask sources:
  - mouth-interior masks on real open-mouth frames  → learns teeth/cavity
  - random elliptical masks on any frame (abundant)  → learns general context fill (sclera, skin, lid)
At edit time the same net fills whatever the edit reveals — mouth opening, vacated iris spot (gaze),
re-pose gaps. Validates the "mask-conditioned, one net" thesis.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_inpaint_v2.py --steps 6000 --amp --compile --wandb
"""
from __future__ import annotations

import argparse, glob, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_inpaint import InpaintUNet, interior_masks
from pyfeat_generator.render._m3.m3_refine import VGGPerceptual

OUR = "/scratch/ljchang/pyfeat_generator/celebvhq"
CHIP = "/scratch/ljchang/au_deep/chips_v25_celebvhq"
JAWOPEN = 24


def random_masks(B, H, dev, rng):
    cy = torch.tensor(rng.integers(70, 190, B), device=dev).float()       # face region
    cx = torch.tensor(rng.integers(70, 190, B), device=dev).float()
    ry = torch.tensor(rng.integers(8, 30, B), device=dev).float()
    rx = torch.tensor(rng.integers(8, 30, B), device=dev).float()
    yy, xx = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(H, device=dev).float(), indexing="ij")
    m = (((yy[None] - cy[:, None, None]) / ry[:, None, None]) ** 2 +
         ((xx[None] - cx[:, None, None]) / rx[:, None, None]) ** 2 < 1).float()
    return m[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--amp", action="store_true")
    ap.add_argument("--compile", action="store_true"); ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); dev = "cuda"; t0 = time.time(); rng = np.random.default_rng(0)
    run = __import__("wandb").init(project="pyfeat_generator", name="m3_inpaint_v2", config=vars(args)) if args.wandb else None
    if run: import wandb

    chunks = sorted(glob.glob(OUR + "/chunk_*"))
    mchips, mmesh, gchips = [], [], []                                     # mouth frames (+mesh), general frames
    for c in chunks:
        name = c.split("/")[-1]
        bs = np.load(c + "/v2_blendshapes.npy"); mesh = np.load(c + "/v2_mesh478.npy"); ok = np.isfinite(mesh).all((1, 2))
        ch = np.load(f"{CHIP}/{name}/chips.npy", mmap_mode="r")
        mr = np.where((bs[:, JAWOPEN] > 0.1) & ok)[0]
        if len(mr): mchips.append(np.ascontiguousarray(ch[mr])); mmesh.append(mesh[mr].astype(np.float32))
        if len(gchips) < 5000:                                            # sample general frames for random masks
            gr = np.where(ok)[0]; gr = rng.choice(gr, min(40, len(gr)), replace=False)
            gchips.append(np.ascontiguousarray(ch[gr]))
    mchips = torch.tensor(np.concatenate(mchips), device=dev); mmesh = torch.tensor(np.concatenate(mmesh), device=dev)
    gchips = torch.tensor(np.concatenate(gchips), device=dev)
    glctx = dr.RasterizeCudaContext()
    mmasks = torch.cat([interior_masks(glctx, mmesh[i:i + 64]) for i in range(0, len(mmesh), 64)])
    print(f"[data] {len(mchips)} mouth + {len(gchips)} general frames, {time.time()-t0:.1f}s")

    net = InpaintUNet().to(dev); perc = VGGPerceptual().to(dev)
    if args.compile: net = torch.compile(net); perc = torch.compile(perc)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)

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
            out = net(inp); comp = img * (1 - m) + out * m
            l1 = (m * (out - img)).abs().sum() / (m.sum() * 3 + 1)
            loss = l1 + perc(comp.clamp(0, 1), img)
        opt.zero_grad(); loss.backward(); opt.step()
        if run and (step + 1) % 50 == 0: run.log({"train/loss": loss.item(), "train/l1": l1.item()}, step=step + 1)
        if (step + 1) % 1000 == 0: print(f"  step {step+1:5d}  loss {loss.item():.4f}")

    sd = (net._orig_mod if hasattr(net, "_orig_mod") else net).state_dict()
    torch.save(sd, "/Storage/Projects/pyfeat_generator/models/inpaint_v2.pt")
    # eval grid: mouth fill + general (eye-region) fill
    with torch.no_grad():
        rows = []
        for mouth in (True, False):
            img, m, inp = make_batch(mouth); out = net(inp).clamp(0, 1); comp = img * (1 - m) + out * m
            rows.append(torch.cat([torch.cat([img[k], inp[k, :3], comp[k]], 2) for k in range(4)], 1))
        grid = torch.cat(rows, 1).cpu().numpy()
    Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save(
        "/scratch/ljchang/pyfeat_generator/m3_inpaint_v2.png")
    print(f"[saved] models/inpaint_v2.pt + m3_inpaint_v2.png\n[time] {time.time()-t0:.1f}s")
    if run: run.log({"eval/grid": wandb.Image(grid.transpose(1, 2, 0))}); run.finish()


if __name__ == "__main__":
    main()
