#!/usr/bin/env python
"""D18 Phase-0 probe: UV machinery for the neural-texture approach (dependency-free, 478 mesh).

Validates the core of deferred-neural-rendering's missing half:
  (1) canonical UV  = front-projection of the canonical neutral mesh, normalized to [0,1] (pose/expr-invariant
      because it's anchored to the CANONICAL mesh, not the live one).
  (2) BAKE  : unwrap the source chip INTO uv space — rasterize triangles at their UV positions, interpolate
              the live mesh's image coords, sample the source -> a UV texture (the 'unwrapped face').
  (3) RENDER: rasterize a (possibly EDITED) mesh in screen space, interpolate canonical UV, grid_sample the
              UV texture -> the source's real high-freq skin mapped onto the (edited) geometry, surface-aligned.
Round-trip on the SAME mesh should reconstruct the face -> proves the UV transport. Then bake(neutral)+render
(edited) = real-texture transfer (the principled, motion-robust version of the screen-space Laplacian band-aid).

    source scripts/nvdiffrast_env.sh && CUDA_VISIBLE_DEVICES=1 \
      /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_uv_probe.py
"""
from __future__ import annotations
import json, sys
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render.resources import find_pyfeat_resource
from pyfeat_generator.render._m3.m3_neural_render import TESS

dev = "cuda"
CANON = find_pyfeat_resource("canonical_face_model.pt")
SRC_CHUNK = "/scratch/ljchang/au_deep/chips_v25_605k/chunk_0000/chips.npy"     # studio (high texture)
SRC_MESH = "/scratch/ljchang/pyfeat_generator/605k/chunk_0000/v2_mesh478.npy"

def canonical_uv(tri):
    """468x2 UV in [0,1] from the canonical neutral mesh's frontal XY (anchored to canonical => view-invariant)."""
    c = torch.load(CANON, map_location="cpu", weights_only=False).float()      # (468,3)
    xy = c[:, :2].clone()
    xy[:, 1] = -xy[:, 1]                                                       # flip y -> image-up
    lo, hi = xy.amin(0), xy.amax(0)
    uv = (xy - lo) / (hi - lo + 1e-6)                                          # -> [0,1]
    return uv.to(tri.device)                                                   # (468,2) on the caller's device

def _clip_from_img(xy01, z=None):
    """[0,1] image coords -> nvdiffrast clip pos (B,V,4). y flips, same as render_buffers."""
    x = xy01[..., 0] * 2 - 1; y = 1 - xy01[..., 1] * 2
    z = torch.zeros_like(x) if z is None else z
    return torch.stack([x, y, z, torch.ones_like(x)], -1).contiguous()

def bake_to_uv(glctx, chip, mesh_xy, uv, tri, R=512):
    """Unwrap source `chip` (3,H,W) into a UV texture (3,R,R). Rasterize tris at UV positions; per uv-texel
    interpolate the live mesh's image xy; sample the source there."""
    uv_pos = _clip_from_img(uv[None])                                         # place verts at their UV (B,V,4)
    rast, _ = dr.rasterize(glctx, uv_pos, tri, (R, R))
    img_xy, _ = dr.interpolate(mesh_xy[None], rast, tri)                      # (1,R,R,2) live image coords per texel
    grid = (img_xy * 2 - 1); grid[..., 1] = -(grid[..., 1])                   # [0,1]img -> grid_sample space (+y flip)
    tex = F.grid_sample(chip[None], grid, align_corners=False, padding_mode="border")[0]
    mask = (rast[..., 3:] > 0).float().permute(0, 3, 1, 2)[0]                 # valid-texel mask (1,R,R)
    return tex, mask                                                          # (3,R,R), (1,R,R)

def render_from_uv(glctx, mesh_xy, uv, tex, tri, H=256):
    """Rasterize mesh (screen space); per pixel interpolate canonical UV; grid_sample the UV texture."""
    pos = _clip_from_img(mesh_xy[None])
    rast, _ = dr.rasterize(glctx, pos, tri, (H, H))
    uvp, _ = dr.interpolate(uv[None], rast, tri)                              # (1,H,H,2) uv per pixel
    grid = (uvp * 2 - 1); grid[..., 1] = -(grid[..., 1])
    out = F.grid_sample(tex[None], grid, align_corners=False, padding_mode="border")[0]
    cov = (rast[..., 3:] > 0).float().permute(0, 3, 1, 2)[0]
    return out, cov

def main():
    glctx = dr.RasterizeCudaContext()
    tri = torch.tensor(np.array(json.load(open(TESS))["triangles"]), dtype=torch.int32, device=dev)
    uv = canonical_uv(tri)
    i = 7
    chip = torch.tensor(np.load(SRC_CHUNK)[i] / 255.0, dtype=torch.float32, device=dev)   # (3,256,256)
    mesh = np.load(SRC_MESH)[i].astype(np.float32)                                          # (478,3)
    print(f"  mesh xy range: x[{mesh[:468,0].min():.2f},{mesh[:468,0].max():.2f}] y[{mesh[:468,1].min():.2f},{mesh[:468,1].max():.2f}]")
    mesh_xy = torch.tensor(mesh[:468, :2], device=dev)

    tex, tmask = bake_to_uv(glctx, chip, mesh_xy, uv, tri)            # unwrap
    recon, cov = render_from_uv(glctx, mesh_xy, uv, tex, tri)         # round-trip (same mesh)
    err = (cov * (recon - chip)).abs().mean().item()
    print(f"  round-trip recon L1 (in-face) = {err:.4f}  (low => UV transport works)")

    def to_img(t): return (t.detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    texvis = to_img((tex * tmask))
    row = np.concatenate([to_img(chip), to_img(cov * recon), to_img((cov * (recon - chip)).abs() * 3)], 1)  # 256x768
    bottom = np.array(Image.fromarray(texvis).resize((row.shape[1], row.shape[1])))                          # 768x768 unwrap
    out = "/scratch/ljchang/pyfeat_generator/uv_probe.png"
    Image.fromarray(np.concatenate([row, bottom], 0)).save(out)
    print(f"  [saved] {out}  top: source | reconstructed | 3x|err| ; bottom: the UV unwrap (baked texture)")

if __name__ == "__main__":
    main()
