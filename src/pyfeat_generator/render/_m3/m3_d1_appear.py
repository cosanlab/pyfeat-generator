#!/usr/bin/env python
"""D1: mask-gated appearance residual for smile (AU12) — appearance-renderer-plan §1, D0-corrected.

The engine (D0): reconstruction against a REAL expressive frame is the only ungameable signal. Setup:
mine neutral→smile pairs per identity (A: AU12<0.1, B: AU12>0.5); render A's texture on B's smile geometry
(nvdiffrast) — this has B's SHAPE but A's NEUTRAL appearance (no teeth/folds = our failure case). A
mask-gated residual generator synthesizes appearance ONLY where needed and composites over the warped
render; supervised to reconstruct REAL B:
    out = α·RGB_app + (1-α)·warped_render ;  loss = L1/VGG(out, B) + adversarial + λα·|α|
NO AU loss in D1.0 — we test whether real-target reconstruction ALONE makes the smile land on a HELD-OUT
detector (graded separately by m3_d1_grade / OF3). Identity is preserved by the (1-α) pass-through.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_d1_appear.py --n-chunks 60 --steps 8000 --amp --wandb
"""
from __future__ import annotations

import argparse, glob, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_neural_render import render_buffers, OUR, CHIP, TESS, V
from pyfeat_generator.render._m3.m3_inpaint_v3 import PatchGAN
from pyfeat_generator.render._m3.m3_refine import VGGPerceptual

AU12 = 9
OUTDIR = "/scratch/ljchang/pyfeat_generator/d1"


class UNetA(nn.Module):
    """refine3d U-Net, in_ch conditioning → 4ch = RGB appearance (3) + attention mask α (1)."""
    def __init__(self, in_ch=7, c=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        def up(i, o): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        self.e1, self.e2, self.e3, self.e4 = blk(in_ch, c), blk(c, c * 2), blk(c * 2, c * 4), blk(c * 4, c * 8)
        self.d4, self.d3, self.d2 = up(c * 8, c * 4), up(c * 8, c * 2), up(c * 4, c)
        self.d1 = nn.ConvTranspose2d(c * 2, 4, 4, 2, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
        d = self.d4(e4); d = self.d3(torch.cat([d, e3], 1)); d = self.d2(torch.cat([d, e2], 1))
        o = self.d1(torch.cat([d, e1], 1))
        return torch.sigmoid(o[:, :3]), torch.sigmoid(o[:, 3:4])     # RGB_app, α


class UNetA2(nn.Module):
    """UNetA + #1 geometry-buffer conditioning (in_ch=11: render,source,cov,normal,disocc) + #2 bilinear upsampling."""
    def __init__(self, in_ch=11, c=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        def up(i, o): return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                           nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())   # bilinear → no checkerboard
        self.e1, self.e2, self.e3, self.e4 = blk(in_ch, c), blk(c, c * 2), blk(c * 2, c * 4), blk(c * 4, c * 8)
        self.d4, self.d3, self.d2 = up(c * 8, c * 4), up(c * 8, c * 2), up(c * 4, c)
        self.d1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(c * 2, 4, 3, 1, 1))

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
        d = self.d4(e4); d = self.d3(torch.cat([d, e3], 1)); d = self.d2(torch.cat([d, e2], 1))
        o = self.d1(torch.cat([d, e1], 1))
        return torch.sigmoid(o[:, :3]), torch.sigmoid(o[:, 3:4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-chunks", type=int, default=60); ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=20); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-d", type=float, default=1e-4); ap.add_argument("--perc", type=float, default=1.0)
    ap.add_argument("--adv", type=float, default=0.05); ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); dev = "cuda"; t0 = time.time(); rng = np.random.default_rng(0)
    os.makedirs(OUTDIR, exist_ok=True)
    run = __import__("wandb").init(project="pyfeat_generator", name="m3_d1_appear", config=vars(args)) if args.wandb else None

    tri = torch.tensor(np.array(json.load(open(TESS))["triangles"]), dtype=torch.int32, device=dev)
    chunks = sorted(glob.glob(OUR + "/chunk_*"))[: args.n_chunks]
    chips, mesh, subj, au12 = [], [], [], []
    for c in chunks:
        name = c.split("/")[-1]
        m = np.load(c + "/v2_mesh478.npy"); s = np.load(c + "/subject.npy"); a = np.load(c + "/au.npy")[:, AU12]
        ch = np.load(f"{CHIP}/{name}/chips.npy"); ok = np.isfinite(m).all((1, 2)) & np.isfinite(a)
        chips.append(ch[ok]); mesh.append(m[ok].astype(np.float32)); subj.append(s[ok]); au12.append(a[ok])
    chips = torch.tensor(np.concatenate(chips)); mesh = torch.tensor(np.concatenate(mesh), device=dev)
    subj = np.concatenate(subj); au12 = np.concatenate(au12)
    clips = np.unique(subj); rng.shuffle(clips); test = set(clips[: max(1, len(clips) // 10)])
    neu, smi = {}, {}
    for i, s in enumerate(subj):
        if au12[i] < 0.10: neu.setdefault(s, []).append(i)
        elif au12[i] > 0.50: smi.setdefault(s, []).append(i)
    pair_clips = [c for c in clips if neu.get(c) and smi.get(c)]
    tr = [c for c in pair_clips if c not in test]; te = [c for c in pair_clips if c in test]
    print(f"[data] {len(chips)} frames, {len(tr)} train / {len(te)} test smile-pair clips, {time.time()-t0:.1f}s")

    def sample(cl, n):
        a, b = [], []
        for _ in range(n):
            c = cl[rng.integers(len(cl))]
            a.append(neu[c][rng.integers(len(neu[c]))]); b.append(smi[c][rng.integers(len(smi[c]))])
        return np.array(a), np.array(b)

    glctx = dr.RasterizeCudaContext()
    G = UNetA(in_ch=7).to(dev); D = PatchGAN().to(dev); perc = VGGPerceptual().to(dev)
    optG = torch.optim.AdamW(G.parameters(), lr=args.lr, weight_decay=1e-4)
    optD = torch.optim.AdamW(D.parameters(), lr=args.lr_d, betas=(0.5, 0.9))

    def batch(cl):
        ai, bi = sample(cl, args.batch)
        cA = chips[ai].to(dev).float() / 255.0; cB = chips[bi].to(dev).float() / 255.0
        with torch.no_grad():
            ren, cov, _, _ = render_buffers(glctx, cA, mesh[ai], mesh[bi], tri)   # A texture on B smile geometry
        return cA, cB, ren, cov

    def gen(cA, ren, cov):
        rgb, alpha = G(torch.cat([ren, cA, cov], 1))
        alpha = alpha * cov                                          # only edit inside the face
        return alpha * rgb + (1 - alpha) * ren, alpha

    for step in range(args.steps):
        cA, cB, ren, cov = batch(tr)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            out, alpha = gen(cA, ren, cov)
            dr_ = D(cB, cov); df = D(out.detach(), cov)
            lossD = F.relu(1 - dr_).mean() + F.relu(1 + df).mean()
        optD.zero_grad(); lossD.backward(); optD.step()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            out, alpha = gen(cA, ren, cov)
            l1 = (cov * (out - cB)).abs().sum() / (cov.sum() * 3 + 1)             # reconstruct REAL smile (primary)
            lp = perc(out.clamp(0, 1), cB)
            ladv = -D(out, cov).mean()
            la = (alpha).mean()
            lossG = l1 + args.perc * lp + args.adv * ladv + args.alpha * la
        optG.zero_grad(); lossG.backward(); optG.step()
        if run and (step + 1) % 50 == 0:
            run.log({"G/l1": l1.item(), "G/perc": lp.item(), "G/adv": ladv.item(), "G/alpha": la.item(), "D/loss": lossD.item()}, step=step + 1)
        if (step + 1) % 1000 == 0:
            with torch.no_grad():
                cA, cB, ren, cov = batch(te); out, alpha = gen(cA, ren, cov)
                l1e = ((cov * (out - cB)).abs().sum() / (cov.sum() * 3 + 1)).item()
                l1r = ((cov * (ren - cB)).abs().sum() / (cov.sum() * 3 + 1)).item()
            print(f"  step {step+1:5d}  l1 {l1.item():.4f} adv {ladv.item():+.2f} alpha {la.item():.3f} | val warped {l1r:.4f} -> gen {l1e:.4f}")

    torch.save({"state_dict": G.state_dict()}, "/Storage/Projects/pyfeat_generator/models/d1_appear.pt")
    # eval dump for held-out OF3 AU-landing: source A | warped | generated | target B
    with torch.no_grad():
        cA, cB, ren, cov = batch(te); out, alpha = gen(cA, ren, cov)
        for nm, arr in [("sourceA", cA), ("warped", ren.clamp(0, 1)), ("generated", out.clamp(0, 1)), ("targetB", cB)]:
            np.save(f"{OUTDIR}/{nm}.npy", (arr.cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
        grid = torch.cat([torch.cat([cA[k], ren[k], (alpha[k].expand(3, -1, -1)), out[k], cB[k]], 2) for k in range(4)], 1).cpu().numpy()
    Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save(f"{OUTDIR}/d1_appear.png")
    print(f"\n  grid cols: source A | warped(A-tex,B-geom) | α mask | generated | target B")
    print(f"  [saved] models/d1_appear.pt + {OUTDIR}/d1_appear.png + per-stage .npy (grade ΔAU12 with m3_d1_grade/OF3)")
    print(f"  gate: generated ΔAU12(OF3 held-out) >> warped ΔAU12 ⇒ real-target reconstruction synthesizes a LANDING smile.")
    if run:
        import wandb; run.log({"eval/grid": wandb.Image(grid.transpose(1, 2, 0))}); run.finish()


if __name__ == "__main__":
    main()
