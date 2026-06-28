#!/usr/bin/env python
"""M3 — neural refinement net via self-reenactment (spec §6, first version).

Self-reenactment: warp source frame A → target frame B's landmarks (same identity), then train a
U-Net to refine the plasticky warp into the real frame B. The warp is fixed preprocessing (R's input,
no grad). Losses = L1 + L2 (LPIPS/ArcFace are drop-in upgrades). Held out by identity. Produces a
source | warp | refined | target comparison.

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python scripts/m3_refine.py --n-chunks 6 --steps 3000
"""
from __future__ import annotations

import argparse
import glob
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from PIL import Image

OUR = "/scratch/ljchang/pyfeat_generator/celebvhq"
CHIP = "/scratch/ljchang/au_deep/chips_v25_celebvhq"


def gaussian_warp(chipA, srcA, dstB, sigma=24.0, G=72, H=256):
    """Warp chipA so landmarks move srcA→dstB (RBF dense flow, GPU, no grad needed).

    chipA (B,3,H,H) float[0,1]; srcA,dstB (B,478,2) px. For each output pixel: sample-pos in A =
    RBF(landmark dst→src). Computed on a G×G grid then upsampled."""
    dev = chipA.device
    ax = torch.linspace(0, H - 1, G, device=dev)
    gy, gx = torch.meshgrid(ax, ax, indexing="ij")
    grid = torch.stack([gx, gy], -1).reshape(1, G * G, 2)                  # (1,G*G,2)
    d2 = ((grid[:, :, None, :] - dstB[:, None, :, :]) ** 2).sum(-1)        # (B,G*G,478)
    w = torch.softmax(-d2 / (2 * sigma ** 2), dim=-1)                      # RBF weights
    samp = torch.einsum("bnk,bkc->bnc", w, srcA)                          # (B,G*G,2) sample-pos in A
    samp = samp.reshape(-1, G, G, 2).permute(0, 3, 1, 2)
    samp = F.interpolate(samp, size=(H, H), mode="bilinear", align_corners=True)
    samp = samp.permute(0, 2, 3, 1)                                       # (B,H,H,2) px
    nrm = samp.clone(); nrm[..., 0] = samp[..., 0] / (H - 1) * 2 - 1; nrm[..., 1] = samp[..., 1] / (H - 1) * 2 - 1
    return F.grid_sample(chipA, nrm, align_corners=True)


class VGGPerceptual(nn.Module):
    """Frozen VGG16 feature-space L1 — penalizes perceptual (not pixel) difference → sharp output."""
    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        vgg = vgg16(weights=VGG16_Weights.DEFAULT).features.eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.slices = nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23]])   # relu1_2..relu4_3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):                                   # x,y in [0,1]
        x = (x - self.mean) / self.std; y = (y - self.mean) / self.std
        loss = 0.0
        for s in self.slices:
            x = s(x); y = s(y); loss = loss + (x - y).abs().mean()
        return loss


def make_grid(A, w, o, B, n=4):
    """Stack n rows of source|warp|refined|target → (3,H*n,W*4) for logging."""
    rows = [torch.cat([A[k], w[k], o[k], B[k]], 2) for k in range(min(n, len(A)))]
    return torch.cat(rows, 1).clamp(0, 1).cpu().numpy()


class UNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        def up(i, o): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        self.e1, self.e2, self.e3, self.e4 = blk(3, c), blk(c, c * 2), blk(c * 2, c * 4), blk(c * 4, c * 8)
        self.d4, self.d3, self.d2 = up(c * 8, c * 4), up(c * 8, c * 2), up(c * 4, c)
        self.d1 = nn.ConvTranspose2d(c * 2, 3, 4, 2, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
        d = self.d4(e4); d = self.d3(torch.cat([d, e3], 1)); d = self.d2(torch.cat([d, e2], 1))
        return x + self.d1(torch.cat([d, e1], 1))                          # residual refinement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-chunks", type=int, default=6)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--pair-window", type=int, default=0,
                    help="0 = any same-clip pair (far, hard warp); >0 = within N frames (close, clean warp)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--perc", type=float, default=1.0, help="VGG perceptual loss weight (0 = L1+L2 only)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the net + VGG (faster hot path)")
    ap.add_argument("--amp", action="store_true", help="bf16 mixed precision (Blackwell tensor cores; ~1.7x)")
    ap.add_argument("--wandb", action="store_true", help="log metrics + images to Weights & Biases")
    ap.add_argument("--wandb-project", default="pyfeat_generator")
    args = ap.parse_args()
    dev = args.device; t0 = time.time()
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, name="m3_refine", job_type="refine", config=vars(args))

    chunks = sorted(glob.glob(OUR + "/chunk_*"))[: args.n_chunks]
    chips, mesh2d, subj, fidx = [], [], [], []
    for c in chunks:
        name = c.split("/")[-1]
        m = np.load(c + "/v2_mesh478.npy"); s = np.load(c + "/subject.npy"); f = np.load(c + "/frame_idx.npy")
        ch = np.load(f"{CHIP}/{name}/chips.npy")
        ok = np.isfinite(m).all((1, 2))
        chips.append(ch[ok]); mesh2d.append((m[ok][:, :, :2] * 256.0).astype(np.float32))
        subj.append(s[ok]); fidx.append(f[ok])
    chips = np.concatenate(chips); mesh2d = np.concatenate(mesh2d)
    subj = np.concatenate(subj); fidx = np.concatenate(fidx)
    # pairs by identity, held out by clip
    clips = np.unique(subj); rng = np.random.default_rng(0); rng.shuffle(clips)
    test = set(clips[: max(1, len(clips) // 10)])
    by = {}
    for i, s in enumerate(subj):
        by.setdefault(s, []).append(i)
    for s in by:
        by[s] = sorted(by[s], key=lambda i: fidx[i])       # time-ordered within clip (for close pairs)
    tr_clips = [c for c in clips if c not in test and len(by[c]) >= 2]
    te_clips = [c for c in clips if c in test and len(by[c]) >= 2]
    print(f"[data] {len(chips)} frames, {len(tr_clips)} train clips / {len(te_clips)} test, {time.time()-t0:.1f}s")

    chips_t = torch.tensor(chips, device=dev)                             # uint8 on GPU
    mesh_t = torch.tensor(mesh2d, device=dev)

    W = args.pair_window
    def sample(clips_list, n):
        a, b = [], []
        for _ in range(n):
            c = clips_list[rng.integers(len(clips_list))]; ii = by[c]
            x = int(rng.integers(len(ii)))
            if W > 0:                                          # close pair: within ±W frames
                lo, hi = max(0, x - W), min(len(ii), x + W + 1)
                y = int(rng.integers(lo, hi))
                k = 0
                while y == x and k < 8:
                    y = int(rng.integers(lo, hi)); k += 1
            else:                                              # any same-clip pair
                y = int(rng.integers(len(ii)))
                while y == x:
                    y = int(rng.integers(len(ii)))
            a.append(ii[x]); b.append(ii[y])
        return np.array(a), np.array(b)

    net = UNet().to(dev)
    perc_net = VGGPerceptual().to(dev) if args.perc > 0 else None
    if args.compile:
        net = torch.compile(net)
        if perc_net is not None:
            perc_net = torch.compile(perc_net)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    for step in range(args.steps):
        ai, bi = sample(tr_clips, args.batch)
        A = chips_t[ai].float() / 255.0; B = chips_t[bi].float() / 255.0
        with torch.no_grad():
            warp = gaussian_warp(A, mesh_t[ai], mesh_t[bi])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            out = net(warp)
            l1 = (out - B).abs().mean(); l2 = ((out - B) ** 2).mean()
            perc = perc_net(out.clamp(0, 1), B) if perc_net is not None else out.new_zeros(())
            loss = l1 + l2 + args.perc * perc
        opt.zero_grad(); loss.backward(); opt.step()                  # bf16: no GradScaler needed
        if run and (step + 1) % 50 == 0:
            run.log({"train/loss": loss.item(), "train/l1": l1.item(), "train/perc": float(perc)}, step=step + 1)
        if (step + 1) % 500 == 0:
            with torch.no_grad():
                ai, bi = sample(te_clips, 64)
                A = chips_t[ai].float() / 255.0; B = chips_t[bi].float() / 255.0
                w = gaussian_warp(A, mesh_t[ai], mesh_t[bi]); o = net(w)
                l1_w = (w - B).abs().mean().item(); l1_o = (o - B).abs().mean().item()
            print(f"  step {step+1:5d}  train {loss.item():.4f}  held-out L1: warp {l1_w:.4f} → refined {l1_o:.4f}")
            if run:
                log = {"eval/warp_l1": l1_w, "eval/refined_l1": l1_o, "eval/improvement": l1_w - l1_o}
                if (step + 1) % 1000 == 0:
                    g = make_grid(A, w, o.clamp(0, 1), B)
                    log["eval/comparison"] = wandb.Image(g.transpose(1, 2, 0), caption="source | warp | refined | target")
                run.log(log, step=step + 1)

    # viz: source | warp | refined | target on held-out pairs
    net.eval()
    with torch.no_grad():
        ai, bi = sample(te_clips, 4)
        A = chips_t[ai].float() / 255.0; B = chips_t[bi].float() / 255.0
        w = gaussian_warp(A, mesh_t[ai], mesh_t[bi]); o = net(w).clamp(0, 1)
        rows = [torch.cat([A[k], w[k], o[k], B[k]], 2) for k in range(4)]   # each: source|warp|refined|target
        grid = torch.cat(rows, 1).cpu().numpy()
    img = Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8))
    out_p = "/scratch/ljchang/pyfeat_generator/m3_refine.png"
    img.save(out_p)
    print(f"[saved] {out_p}  (rows: source | warp | refined | target)\n[time] {time.time()-t0:.1f}s")
    if run:
        run.log({"eval/final": wandb.Image(grid.transpose(1, 2, 0), caption="source | warp | refined | target")})
        run.finish()


if __name__ == "__main__":
    main()
