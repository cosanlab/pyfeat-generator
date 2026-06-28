#!/usr/bin/env python
"""Unified disocclusion inpainter — self-supervised on REAL open mouths.

The field-standard fix (spec §12): mask the disoccluded region, let a learned net inpaint it. We mine
real open-mouth frames (jawOpen high → real teeth/tongue visible), MASK the mouth interior, and train a
mask-conditioned U-Net to reconstruct it from surrounding context. At edit time the same net fills the
interior that a jaw-open edit reveals (where the source has no pixels). Mask-conditioned so it extends
to gaze/re-pose disocclusion later — same net, different mask.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_inpaint.py --steps 4000 --amp --compile --wandb
"""
from __future__ import annotations

import argparse, glob, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster on MPS/CPU
from pyfeat_generator.render._m3.m3_mouth_interior import RING
from pyfeat_generator.render._m3.m3_refine import VGGPerceptual

OUR = "/scratch/ljchang/pyfeat_generator/celebvhq"
CHIP = "/scratch/ljchang/au_deep/chips_v25_celebvhq"
JAWOPEN = 24


class InpaintUNet(nn.Module):
    """4ch (blanked RGB + mask) → 3ch inpainted RGB."""
    def __init__(self, c=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())
        self.e1, self.e2, self.e3, self.e4 = blk(4, c), blk(c, c * 2), blk(c * 2, c * 4), blk(c * 4, c * 4)
        self.d3, self.d2, self.d1 = blk(c * 8, c * 2), blk(c * 4, c), blk(c * 2, c)
        self.out = nn.Conv2d(c, 3, 3, 1, 1)
        self.pool = nn.MaxPool2d(2); self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        d = self.d3(torch.cat([self.up(e4), e3], 1))
        d = self.d2(torch.cat([self.up(d), e2], 1))
        d = self.d1(torch.cat([self.up(d), e1], 1))
        return torch.sigmoid(self.out(d))


def interior_masks(glctx, meshes, H=256, zscale=4.0, dilate=4):
    """meshes (N,478,3) → mouth-interior coverage masks (N,1,H,W)."""
    ring = meshes[:, RING]; cen = ring.mean(1, keepdim=True)
    vv = torch.cat([ring, cen], 1); R = len(RING)
    tri = torch.tensor([[R, i, (i + 1) % R] for i in range(R)], dtype=torch.int32, device=meshes.device)
    x = vv[..., 0] * 2 - 1; y = 1 - vv[..., 1] * 2; z = vv[..., 2] * zscale
    pos = torch.stack([x, y, z, torch.ones_like(x)], -1).contiguous()
    rast, _ = dr.rasterize(glctx, pos, tri, (H, H))
    m = (rast[..., 3] > 0).float().flip(1)[:, None]
    if dilate:
        m = F.max_pool2d(m, dilate * 2 + 1, 1, dilate)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--jawopen", type=float, default=0.1)
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--compile", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); dev = "cuda"; t0 = time.time()
    run = None
    if args.wandb:
        import wandb; run = wandb.init(project="pyfeat_generator", name="m3_inpaint", config=vars(args))

    # mine open-mouth frames across all chunks
    by_chunk = {}
    for c in sorted(glob.glob(OUR + "/chunk_*")):
        bs = np.load(c + "/v2_blendshapes.npy"); ok = np.isfinite(np.load(c + "/v2_mesh478.npy")).all((1, 2))
        rows = np.where((bs[:, JAWOPEN] > args.jawopen) & ok)[0]
        if len(rows): by_chunk[c] = rows
    chips, meshes = [], []
    for c, rows in by_chunk.items():
        name = c.split("/")[-1]
        ch = np.load(f"{CHIP}/{name}/chips.npy", mmap_mode="r")[rows]
        chips.append(np.ascontiguousarray(ch)); meshes.append(np.load(c + "/v2_mesh478.npy")[rows].astype(np.float32))
    chips = torch.tensor(np.concatenate(chips), device=dev)               # (N,3,256,256) uint8
    meshes = torch.tensor(np.concatenate(meshes), device=dev)
    glctx = dr.RasterizeCudaContext()
    masks = torch.cat([interior_masks(glctx, meshes[i:i + 64]) for i in range(0, len(meshes), 64)])  # (N,1,H,W)
    N = len(chips); ntr = int(N * 0.9)
    print(f"[data] {N} open-mouth frames ({ntr} train / {N-ntr} eval), {time.time()-t0:.1f}s")

    net = InpaintUNet().to(dev); perc = VGGPerceptual().to(dev)
    if args.compile:
        net = torch.compile(net); perc = torch.compile(perc)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(0)

    def batch(lo, hi, n):
        idx = torch.tensor(rng.integers(lo, hi, n), device=dev)
        img = chips[idx].float() / 255.0; m = masks[idx]
        fill = (img * (1 - m)).sum((2, 3), keepdim=True) / ((1 - m).sum((2, 3), keepdim=True) + 1)  # surround mean
        blanked = img * (1 - m) + fill * m
        return img, m, torch.cat([blanked, m], 1)

    for step in range(args.steps):
        img, m, inp = batch(0, ntr, args.batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            out = net(inp); comp = img * (1 - m) + out * m
            l1 = (m * (out - img)).abs().sum() / (m.sum() * 3 + 1)
            loss = l1 + perc(comp.clamp(0, 1), img)
        opt.zero_grad(); loss.backward(); opt.step()
        if run and (step + 1) % 50 == 0:
            run.log({"train/loss": loss.item(), "train/l1_hole": l1.item()}, step=step + 1)
        if (step + 1) % 500 == 0:
            with torch.no_grad():
                img, m, inp = batch(ntr, N, args.batch); out = net(inp).clamp(0, 1)
                l1e = ((m * (out - img)).abs().sum() / (m.sum() * 3 + 1)).item()
            print(f"  step {step+1:5d}  hole-L1 {l1e:.4f}")
            if run: run.log({"eval/hole_l1": l1e}, step=step + 1)

    # eval grid: real | masked-input | inpainted-composite
    with torch.no_grad():
        img, m, inp = batch(ntr, N, 6); out = net(inp).clamp(0, 1)
        comp = img * (1 - m) + out * m
        cols = []
        for k in range(6):
            cols.append(torch.cat([img[k], inp[k, :3], comp[k]], 2))      # 3 panels stacked horizontally
        grid = torch.cat(cols, 1).cpu().numpy()
    Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save(
        "/scratch/ljchang/pyfeat_generator/m3_inpaint.png")
    sd = (net._orig_mod if hasattr(net, "_orig_mod") else net).state_dict()
    torch.save(sd, "/Storage/Projects/pyfeat_generator/models/inpaint.pt")
    print(f"[saved] m3_inpaint.png + models/inpaint.pt\n[time] {time.time()-t0:.1f}s")
    if run: run.log({"eval/grid": wandb.Image(grid.transpose(1, 2, 0))}); run.finish()


if __name__ == "__main__":
    main()
