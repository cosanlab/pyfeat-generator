#!/usr/bin/env python
"""N1: buffer-conditioned neural renderer (M3-C, neural-renderer-plan §2).

refine3d already refines the raw back-projected render (no separate inpaint net) — supervised on the real
target, it implicitly corrects disocclusion. N1's delta is to CONDITION it on the rasterized geometry
buffers — coverage, screen-space normal, and the EXACT disocclusion mask (mouth interior, which we know
from geometry, not predict) — so the net knows WHERE the render is unreliable and must hallucinate. We
train render-only (the refine3d baseline) vs buffer-conditioned head-to-head on identical pairs and report
held-out reconstruction overall AND in the disoccluded region, plus independent ArcFace id-cos.

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_neural_render.py --n-chunks 20 --steps 4000 --amp --wandb
"""
from __future__ import annotations

import argparse, glob, json, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster on MPS/CPU
from pyfeat_generator.render._m3.m3_refine import VGGPerceptual
from pyfeat_generator.render._m3.m3_inpaint import interior_masks
from pyfeat_generator.pyfeat_io import PyFeatExtractor

from pyfeat_generator.render.resources import find_pyfeat_resource
OUR = "/scratch/ljchang/pyfeat_generator/celebvhq"
CHIP = "/scratch/ljchang/au_deep/chips_v25_celebvhq"
TESS = find_pyfeat_resource("canonical_face_tessellation.json")
V = 468


class UNetN(nn.Module):
    """refine3d U-Net with configurable input channels (geometry-buffer conditioning)."""
    def __init__(self, in_ch=3, c=32):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        def up(i, o): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        self.e1, self.e2, self.e3, self.e4 = blk(in_ch, c), blk(c, c * 2), blk(c * 2, c * 4), blk(c * 4, c * 8)
        self.d4, self.d3, self.d2 = up(c * 8, c * 4), up(c * 8, c * 2), up(c * 4, c)
        self.d1 = nn.ConvTranspose2d(c * 2, 3, 4, 2, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
        d = self.d4(e4); d = self.d3(torch.cat([d, e3], 1)); d = self.d2(torch.cat([d, e2], 1))
        return torch.sigmoid(self.d1(torch.cat([d, e1], 1)))


def vertex_normals(v, tri):
    v0, v1, v2 = v[:, tri[:, 0]], v[:, tri[:, 1]], v[:, tri[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)                     # area-weighted face normals
    vn = torch.zeros_like(v)
    for k in range(3):
        vn.index_add_(1, tri[:, k], fn)
    return F.normalize(vn, dim=-1)


def render_buffers(glctx, chipsA, meshA, meshB, tri, H=256, zscale=4.0, rast=None, pos=None, disocc=None):
    """A's texture on B's geometry + geometry buffers → render(3), cover(1), normal(3), disocc(1).
    Pass precomputed `rast`+`pos` (and `disocc`) to skip re-rasterizing meshB — callers that already
    rasterized the same edited mesh (see ExpressionRenderer._rast_mesh) reuse it here."""
    grid = (meshA[:, :V, :2] * 2 - 1)[:, None]
    colors = F.grid_sample(chipsA, grid, align_corners=True)[:, :, 0].permute(0, 2, 1).contiguous()
    vb = meshB[:, :V]
    if rast is None:
        x = vb[..., 0] * 2 - 1; y = 1 - vb[..., 1] * 2; z = vb[..., 2] * zscale
        pos = torch.stack([x, y, z, torch.ones_like(x)], -1).contiguous()
        rast, _ = dr.rasterize(glctx, pos, tri, (H, H))
    col, _ = dr.interpolate(colors, rast, tri); col = dr.antialias(col, rast, pos, tri)
    render = col.flip(1).permute(0, 3, 1, 2).clamp(0, 1)
    cover = (rast[..., 3] > 0).float().flip(1)[:, None]
    vn = vertex_normals(vb, tri).contiguous()
    nrm, _ = dr.interpolate(vn, rast, tri)
    normal = F.normalize(nrm.flip(1).permute(0, 3, 1, 2), dim=1) * cover
    if disocc is None:
        disocc = interior_masks(glctx, meshB, H=H)                 # exact mouth-interior disocclusion mask
    return render, cover, normal, disocc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-chunks", type=int, default=20); ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--perc", type=float, default=1.0); ap.add_argument("--pair-window", type=int, default=4)
    ap.add_argument("--pairs", choices=["window", "disocc"], default="disocc")
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); dev = "cuda"; t0 = time.time()
    run = __import__("wandb").init(project="pyfeat_generator", name="m3_neural_render", config=vars(args)) if args.wandb else None

    tri = torch.tensor(np.array(json.load(open(TESS))["triangles"]), dtype=torch.int64, device=dev)
    chunks = sorted(glob.glob(OUR + "/chunk_*"))[: args.n_chunks]
    chips, mesh, subj, fidx, jaw = [], [], [], [], []
    for c in chunks:
        name = c.split("/")[-1]
        m = np.load(c + "/v2_mesh478.npy"); s = np.load(c + "/subject.npy"); f = np.load(c + "/frame_idx.npy")
        bs = np.load(c + "/v2_blendshapes.npy")[:, 24]            # jawOpen, for disocclusion-focused pairing
        ch = np.load(f"{CHIP}/{name}/chips.npy"); ok = np.isfinite(m).all((1, 2))
        chips.append(ch[ok]); mesh.append(m[ok].astype(np.float32)); subj.append(s[ok]); fidx.append(f[ok]); jaw.append(bs[ok])
    chips = torch.tensor(np.concatenate(chips))                   # keep on CPU (move batches to GPU on demand)
    mesh = torch.tensor(np.concatenate(mesh), device=dev)
    subj = np.concatenate(subj); fidx = np.concatenate(fidx); jaw = np.concatenate(jaw)
    clips = np.unique(subj); rng = np.random.default_rng(0); rng.shuffle(clips)
    test = set(clips[: max(1, len(clips) // 10)])
    by, lojaw, hijaw = {}, {}, {}
    for i, s in enumerate(subj):
        by.setdefault(s, []).append(i)
    for s in by:
        by[s] = sorted(by[s], key=lambda i: fidx[i])
        lojaw[s] = [i for i in by[s] if jaw[i] < 0.05]            # ~closed mouth
        hijaw[s] = [i for i in by[s] if jaw[i] > 0.20]            # open mouth (real interior visible)
    # DISOCCLUSION-FOCUSED: clips that have both a closed and an open frame (so the render genuinely lacks B's interior)
    disocc_ok = lambda c: len(lojaw[c]) and len(hijaw[c])
    tr = [c for c in clips if c not in test and (disocc_ok(c) if args.pairs == "disocc" else len(by[c]) >= 2)]
    te = [c for c in clips if c in test and (disocc_ok(c) if args.pairs == "disocc" else len(by[c]) >= 2)]
    print(f"[data] {len(chips)} frames, {len(tr)} train / {len(te)} test clips ({args.pairs} pairs), {time.time()-t0:.1f}s")

    W = args.pair_window
    def sample(cl, n):
        a, b = [], []
        for _ in range(n):
            c = cl[rng.integers(len(cl))]
            if args.pairs == "disocc":                            # A = closed mouth, B = open mouth (same identity)
                a.append(lojaw[c][rng.integers(len(lojaw[c]))]); b.append(hijaw[c][rng.integers(len(hijaw[c]))])
            else:
                ii = by[c]; x = int(rng.integers(len(ii)))
                lo, hi = max(0, x - W), min(len(ii), x + W + 1); y = int(rng.integers(lo, hi)); k = 0
                while y == x and k < 8:
                    y = int(rng.integers(lo, hi)); k += 1
                a.append(ii[x]); b.append(ii[y])
        return np.array(a), np.array(b)

    glctx = dr.RasterizeCudaContext()
    tri32 = tri.to(torch.int32)
    perc = VGGPerceptual().to(dev)

    def get_batch(cl):
        ai, bi = sample(cl, args.batch)
        cA = chips[ai].to(dev).float() / 255.0; cB = chips[bi].to(dev).float() / 255.0   # chips on CPU; move per batch
        with torch.no_grad():
            ren, cov, nrm, dis = render_buffers(glctx, cA, mesh[ai], mesh[bi], tri32)
        return cA, cB, ren, cov, nrm, dis

    def train_net(use_buffers):
        net = UNetN(in_ch=8 if use_buffers else 3).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
        soff = args.steps if use_buffers else 0                    # per-net step offset (wandb steps must be monotonic)
        for step in range(args.steps):
            cA, cB, ren, cov, nrm, dis = get_batch(tr)
            inp = torch.cat([ren, cov, nrm, dis], 1) if use_buffers else ren
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                out = net(inp); comp = cov * out + (1 - cov) * cB
                l1 = (cov * (out - cB)).abs().sum() / (cov.sum() * 3 + 1)
                loss = l1 + args.perc * perc(comp.clamp(0, 1), cB)
            opt.zero_grad(); loss.backward(); opt.step()
            tag = "buf" if use_buffers else "base"
            if run and (step + 1) % 50 == 0:
                run.log({f"{tag}/loss": loss.item(), f"{tag}/l1_face": l1.item()}, step=soff + step + 1)
            if (step + 1) % 500 == 0:                              # periodic held-out eval for live monitoring
                net.eval()
                with torch.no_grad():
                    cA2, cB2, r2, c2, n2, d2 = get_batch(te)
                    o2 = net(torch.cat([r2, c2, n2, d2], 1) if use_buffers else r2).clamp(0, 1)
                    ef = ((c2 * (o2 - cB2)).abs().sum() / (c2.sum() * 3 + 1)).item()
                    em = ((d2 * (o2 - cB2)).abs().sum() / (d2.sum() * 3 + 1)).item()
                net.train()
                if run: run.log({f"{tag}/val_face_l1": ef, f"{tag}/val_mouth_l1": em}, step=soff + step + 1)
                if (step + 1) % 1000 == 0:
                    print(f"   [{'buffers' if use_buffers else 'render-only'}] step {step+1} loss {loss.item():.4f} val_mouth_l1 {em:.4f}")
        net.eval(); return net

    fex = PyFeatExtractor(device=dev)
    def idcos(a, b):
        ea = fex.multitask_on_chips((a * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy())["identity"]
        eb = fex.multitask_on_chips((b * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy())["identity"]
        ea = ea / (np.linalg.norm(ea, axis=1, keepdims=True) + 1e-8); eb = eb / (np.linalg.norm(eb, axis=1, keepdims=True) + 1e-8)
        return float((ea * eb).sum(1).mean())

    @torch.no_grad()
    def evaluate(net, use_buffers, nb=8):
        l1f, l1m, ids = [], [], []
        for _ in range(nb):
            cA, cB, ren, cov, nrm, dis = get_batch(te)
            inp = torch.cat([ren, cov, nrm, dis], 1) if use_buffers else ren
            out = net(inp).clamp(0, 1); comp = cov * out + (1 - cov) * cB
            l1f.append(((cov * (out - cB)).abs().sum() / (cov.sum() * 3 + 1)).item())
            l1m.append(((dis * (out - cB)).abs().sum() / (dis.sum() * 3 + 1)).item())   # disoccluded (mouth) region
            ids.append(idcos(comp, cB))
        return np.mean(l1f), np.mean(l1m), np.mean(ids)

    print("\n  N1 — BUFFER-CONDITIONED NEURAL RENDERER vs render-only (held-out identities)")
    print(f"    {'net':<16}{'face-L1↓':>10}{'mouth-L1↓':>11}{'id-cos↑':>9}")
    # raw render baseline (no net) for reference
    rl1f, rl1m, rid = [], [], []
    for _ in range(8):
        cA, cB, ren, cov, nrm, dis = get_batch(te)
        rl1f.append(((cov * (ren - cB)).abs().sum() / (cov.sum() * 3 + 1)).item())
        rl1m.append(((dis * (ren - cB)).abs().sum() / (dis.sum() * 3 + 1)).item())
        rid.append(idcos(cov * ren + (1 - cov) * cB, cB))
    print(f"    {'raw render':<16}{np.mean(rl1f):>10.4f}{np.mean(rl1m):>11.4f}{np.mean(rid):>9.4f}")
    if run: run.log({"final/raw_face_l1": np.mean(rl1f), "final/raw_mouth_l1": np.mean(rl1m), "final/raw_id": np.mean(rid)})
    saved = None
    for use_buffers in (False, True):
        net = train_net(use_buffers)
        f, m, i = evaluate(net, use_buffers)
        print(f"    {('buffers' if use_buffers else 'render-only'):<16}{f:>10.4f}{m:>11.4f}{i:>9.4f}")
        if run:
            tag = "buf" if use_buffers else "base"
            run.log({f"final/{tag}_face_l1": f, f"final/{tag}_mouth_l1": m, f"final/{tag}_id": i})
        if use_buffers: saved = net
    torch.save({"state_dict": saved.state_dict(), "in_ch": 8}, "/Storage/Projects/pyfeat_generator/models/neural_render.pt")

    with torch.no_grad():                                          # eval grid: source | render | refined | target
        cA, cB, ren, cov, nrm, dis = get_batch(te)
        out = saved(torch.cat([ren, cov, nrm, dis], 1)).clamp(0, 1); comp = cov * out + (1 - cov) * cB
        rows = [torch.cat([cA[k], ren[k], comp[k], cB[k]], 2) for k in range(4)]
        grid = torch.cat(rows, 1).cpu().numpy()
    Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save(
        "/scratch/ljchang/pyfeat_generator/m3_neural_render.png")
    print(f"\n  gate: buffers should beat render-only in the mouth (disoccluded) region at equal face-L1/id.")
    print(f"  [saved] models/neural_render.pt + m3_neural_render.png\n[time] {time.time()-t0:.1f}s")
    if run:
        import wandb
        run.log({"eval/grid": wandb.Image(grid.transpose(1, 2, 0))}); run.finish()


if __name__ == "__main__":
    main()
