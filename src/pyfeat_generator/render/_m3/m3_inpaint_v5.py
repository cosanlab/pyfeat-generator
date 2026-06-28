#!/usr/bin/env python
"""Inpainter v5 — ConvNeXt-V2 FCMAE backbone. Strong masked-reconstruction priors for robust teeth.

v4 (from-scratch UNet on diverse data) fixed the worst color failure but teeth stayed face-inconsistent — the
small net lacks priors. ConvNeXt-V2's `.fcmae` weights ARE a pretrained masked autoencoder (= inpainting), so
we init from a model that already knows skin/teeth/texture at ImageNet-22k scale. Encoder (4-ch stem: masked-RGB
+ mask, timm adapts the pretrained stem) + UNet decoder → RGB; ImageNet-normalized RGB in; torch.compile.
Same self-supervised mouth-masking on the diverse union as v4.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_inpaint_v5.py --steps 6000 --amp --wandb
"""
from __future__ import annotations

import argparse, glob, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import timm
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_inpaint import interior_masks, JAWOPEN
from pyfeat_generator.render._m3.m3_inpaint_v2 import random_masks
from pyfeat_generator.render._m3.m3_inpaint_v3 import PatchGAN
from pyfeat_generator.render._m3.m3_inpaint_v4 import SOURCES, PER
from pyfeat_generator.render._m3.m3_face_perceptual import FacePerceptual

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class InpaintCNX(nn.Module):
    """ConvNeXt-V2 FCMAE encoder (4-ch) + UNet decoder → inpainted RGB."""
    def __init__(self, variant="convnextv2_base", dev="cuda"):
        super().__init__()
        self.enc = timm.create_model(f"{variant}.fcmae", features_only=True, pretrained=True, in_chans=4)
        chs = self.enc.feature_info.channels()                      # e.g. base [128,256,512,1024]
        self.register_buffer("mean", IMNET_MEAN); self.register_buffer("std", IMNET_STD)

        def up(ic, sk, oc):
            return nn.ModuleDict({"c": nn.Sequential(
                nn.Conv2d(ic + sk, oc, 3, 1, 1), nn.GroupNorm(8, oc), nn.GELU(),
                nn.Conv2d(oc, oc, 3, 1, 1), nn.GroupNorm(8, oc), nn.GELU())})
        self.u1 = up(chs[3], chs[2], chs[2]); self.u2 = up(chs[2], chs[1], chs[1])
        self.u3 = up(chs[1], chs[0], chs[0]); self.u4 = up(chs[0], 0, 64); self.u5 = up(64, 0, 32)
        self.out = nn.Conv2d(32, 3, 3, 1, 1)

    def _up(self, blk, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None: x = torch.cat([x, skip], 1)
        return blk["c"](x)

    def forward(self, x):                                           # x: (B,4,H,W) masked-RGB + mask
        xn = torch.cat([(x[:, :3] - self.mean) / self.std, x[:, 3:]], 1)
        f1, f2, f3, f4 = self.enc(xn)                              # strides 4,8,16,32
        d = self._up(self.u1, f4, f3); d = self._up(self.u2, d, f2); d = self._up(self.u3, d, f1)
        d = self._up(self.u4, d); d = self._up(self.u5, d)
        return torch.sigmoid(self.out(d))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--adv", type=float, default=0.05); ap.add_argument("--variant", default="convnextv2_base")
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); dev = "cuda"; t0 = time.time(); rng = np.random.default_rng(0)
    run = __import__("wandb").init(project="pyfeat_generator", name="m3_inpaint_v5", config=vars(args)) if args.wandb else None
    if run: import wandb

    mchips, mmesh, gchips = [], [], []
    for fdir, cdir, nlim in SOURCES:
        got = 0
        for c in sorted(glob.glob(fdir + "/chunk_*"))[:nlim]:
            name = c.split("/")[-1]; cf = f"{cdir}/{name}/chips.npy"
            if not os.path.exists(cf): continue
            bs = np.load(c + "/v2_blendshapes.npy"); mesh = np.load(c + "/v2_mesh478.npy"); ok = np.isfinite(mesh).all((1, 2))
            ch = np.load(cf, mmap_mode="r"); mr = np.where((bs[:, JAWOPEN] > 0.06) & ok)[0]
            if len(mr) and got < PER:
                mr = mr[: PER - got]; mchips.append(np.ascontiguousarray(ch[mr])); mmesh.append(mesh[mr].astype(np.float32)); got += len(mr)
            if sum(len(x) for x in gchips) < 8000:
                gr = np.where(ok)[0]; gr = rng.choice(gr, min(30, len(gr)), replace=False); gchips.append(np.ascontiguousarray(ch[gr]))
    mchips = torch.tensor(np.concatenate(mchips), device=dev); mmesh = torch.tensor(np.concatenate(mmesh), device=dev)
    gchips = torch.tensor(np.concatenate(gchips), device=dev)
    glctx = dr.RasterizeCudaContext()
    mmasks = torch.cat([interior_masks(glctx, mmesh[i:i + 64]) for i in range(0, len(mmesh), 64)])
    print(f"[data] {len(mchips)} mouth + {len(gchips)} general (diverse union), {time.time()-t0:.1f}s")

    G = InpaintCNX(args.variant, dev).to(dev); D = PatchGAN().to(dev); perc = FacePerceptual(dev)
    Gc = torch.compile(G)
    optG = torch.optim.AdamW(G.parameters(), lr=args.lr, weight_decay=1e-4)
    optD = torch.optim.AdamW(D.parameters(), lr=args.lr_d, betas=(0.5, 0.9))
    print(f"[model] {args.variant}.fcmae | enc channels {G.enc.feature_info.channels()} | compiled")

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
            out = Gc(inp); comp = img * (1 - m) + out * m
            lossD = F.relu(1 - D(img, m)).mean() + F.relu(1 + D(comp.detach(), m)).mean()
        optD.zero_grad(); lossD.backward(); optD.step()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            out = Gc(inp); comp = img * (1 - m) + out * m
            l1 = (m * (out - img)).abs().sum() / (m.sum() * 3 + 1); lp = perc(comp.clamp(0, 1), img); ladv = -D(comp, m).mean()
            lossG = l1 + lp + args.adv * ladv
        optG.zero_grad(); lossG.backward(); optG.step()
        if run and (step + 1) % 50 == 0:
            run.log({"G/l1": l1.item(), "G/perc": lp.item(), "G/adv": ladv.item(), "D/loss": lossD.item()}, step=step + 1)
        if (step + 1) % 1000 == 0:
            print(f"  step {step+1:5d}  l1 {l1.item():.4f}  perc {lp.item():.4f}  adv {ladv.item():+.3f}  D {lossD.item():.3f}")

    torch.save({"state_dict": G.state_dict(), "variant": args.variant}, "/Storage/Projects/pyfeat_generator/models/inpaint_v5.pt")
    with torch.no_grad():
        rows = []
        for mouth in (True, False):
            img, m, inp = make_batch(mouth); out = G(inp).clamp(0, 1); comp = img * (1 - m) + out * m
            rows.append(torch.cat([torch.cat([img[k], inp[k, :3], comp[k]], 2) for k in range(4)], 1))
        grid = torch.cat(rows, 1).cpu().numpy()
    Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save("/scratch/ljchang/pyfeat_generator/m3_inpaint_v5.png")
    print(f"[saved] models/inpaint_v5.pt ({args.variant}) + m3_inpaint_v5.png\n[time] {time.time()-t0:.1f}s")
    if run: run.log({"eval/grid": wandb.Image(grid.transpose(1, 2, 0))}); run.finish()

if __name__ == "__main__":
    main()
