"""Pure-PyTorch, device-agnostic drop-in for the subset of ``nvdiffrast.torch`` this
project uses (CUDA / MPS / CPU). Lets the full warp→generator→composite path run on a
Mac (MPS) for prototyping; nvdiffrast stays the fast/oracle backend on CUDA.

API parity (same signatures + output conventions as nvdiffrast.torch):

    ctx = RasterizeCudaContext()                       # no-op holder; kept for drop-in
    rast, rast_db = rasterize(ctx, pos, tri, (H, W))   # rast: (N,H,W,4) = (u, v, z, tri_id+1)
    out,  out_da  = interpolate(attr, rast, tri)       # (N,H,W,C), barycentric gather
    color         = antialias(color, rast, pos, tri)   # forward edge AA

Conventions matched to nvdiffrast (verified empirically against the CUDA oracle in
scripts/m3_torch_raster_parity.py):
  * ``pos`` is clip-space homogeneous (N,V,4); perspective divide by w is applied
    (this project always passes w=1, i.e. orthographic, so it's a no-op there).
  * NDC x,y in [-1,1] map to pixel centres; **row 0 is the bottom** of the image
    (y=-1), exactly like nvdiffrast — callers ``.flip(1)`` to get a top-down image.
  * ``rast[...,3]`` is the 1-based triangle id (0 = background / empty pixel).
  * barycentrics: ``u`` weights vertex 0, ``v`` weights vertex 1, vertex 2 gets
    ``1-u-v`` — so ``interpolate`` computes ``u*a0 + v*a1 + (1-u-v)*a2``.
  * nearest surface = smallest NDC z (OpenGL depth convention).

This is a FORWARD-only rasterizer (inference). No analytic-AA gradients — training /
fitting stays on nvdiffrast/CUDA. It is differentiable w.r.t. attributes through
``interpolate`` (plain barycentric ops), which is all inference needs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "RasterizeContext", "RasterizeCudaContext", "RasterizeGLContext",
    "rasterize", "interpolate", "antialias",
]


class RasterizeContext:
    """No-op stand-in for nvdiffrast's GL/CUDA context (kept so call sites are drop-in)."""

    def __init__(self, *args, **kwargs):
        pass


# drop-in aliases for the names the codebase constructs
RasterizeCudaContext = RasterizeContext
RasterizeGLContext = RasterizeContext


def _cross2d(ax: Tensor, ay: Tensor, bx: Tensor, by: Tensor) -> Tensor:
    return ax * by - ay * bx


@torch.no_grad()
def _rasterize_one(pix: Tensor, z: Tensor, tri: Tensor, H: int, W: int,
                   tile: int, eps: float) -> Tensor:
    """One image. pix: (V,2) pixel-space vertex coords; z: (V,) NDC depth; tri: (F,3) long.
    Returns rast (H,W,4) = (u, v, z, tri_id+1).

    Tile-binned: the image is split into ``tile``x``tile`` blocks and each block only
    tests triangles whose bounding box overlaps it (per-tile triangle culling). For a
    low-poly mesh this cuts the pixel x triangle work ~30x vs brute force. The per-pixel
    math is identical to brute force, so rasterization output is unchanged."""
    dev, dt = pix.device, pix.dtype
    v0, v1, v2 = pix[tri[:, 0]], pix[tri[:, 1]], pix[tri[:, 2]]            # (F,2) each
    z0, z1, z2 = z[tri[:, 0]], z[tri[:, 1]], z[tri[:, 2]]                  # (F,)
    area = _cross2d(v1[:, 0] - v0[:, 0], v1[:, 1] - v0[:, 1],
                    v2[:, 0] - v0[:, 0], v2[:, 1] - v0[:, 1])             # (F,) signed 2*area
    keep = area.abs() >= eps                                              # drop degenerate faces
    inv_area = torch.where(keep, 1.0 / area, torch.zeros_like(area))
    fx = torch.stack([v0[:, 0], v1[:, 0], v2[:, 0]], 0)                   # (3,F)
    fy = torch.stack([v0[:, 1], v1[:, 1], v2[:, 1]], 0)
    fxmin, fxmax = fx.min(0).values, fx.max(0).values                    # per-face bbox (px)
    fymin, fymax = fy.min(0).values, fy.max(0).values

    out = torch.zeros(H, W, 4, device=dev, dtype=dt)
    for y0 in range(0, H, tile):
        y1 = min(y0 + tile, H)
        rowsel = keep & (fymax >= y0 - 1) & (fymin <= y1)                # faces touching this tile-row
        for x0 in range(0, W, tile):
            x1 = min(x0 + tile, W)
            sel = rowsel & (fxmax >= x0 - 1) & (fxmin <= x1)            # faces touching this tile
            fi = sel.nonzero(as_tuple=False).squeeze(1)                  # (k,) global face ids
            if fi.numel() == 0:
                continue
            a0, a1, a2 = v0[fi], v1[fi], v2[fi]                          # (k,2)
            iz0, iz1, iz2 = z0[fi], z1[fi], z2[fi]
            ia = inv_area[fi]
            ys = torch.arange(y0, y1, device=dev, dtype=dt)
            xs = torch.arange(x0, x1, device=dev, dtype=dt)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            qx = gx.reshape(-1)[:, None]; qy = gy.reshape(-1)[:, None]   # (T,1)
            w0 = _cross2d(a1[:, 0] - qx, a1[:, 1] - qy, a2[:, 0] - qx, a2[:, 1] - qy) * ia
            w1 = _cross2d(a2[:, 0] - qx, a2[:, 1] - qy, a0[:, 0] - qx, a0[:, 1] - qy) * ia
            w2 = _cross2d(a0[:, 0] - qx, a0[:, 1] - qy, a1[:, 0] - qx, a1[:, 1] - qy) * ia
            inside = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)          # (T,k)
            depth = w0 * iz0 + w1 * iz1 + w2 * iz2
            depth = torch.where(inside, depth, depth.new_full((), float("inf")))
            best = torch.argmin(depth, dim=1)                            # (T,) into k
            has = inside.any(dim=1)
            rows = torch.arange(best.shape[0], device=dev)
            u = w0[rows, best]                                           # nvdiffrast: u weights vertex 0
            v = w1[rows, best]                                           # nvdiffrast: v weights vertex 1
            zz = depth[rows, best]
            tid = (fi[best] + 1).to(dt)                                  # map local k -> global face id
            th, tw = y1 - y0, x1 - x0
            blk = torch.zeros(th * tw, 4, device=dev, dtype=dt)
            blk[:, 0] = torch.where(has, u, blk[:, 0])
            blk[:, 1] = torch.where(has, v, blk[:, 1])
            blk[:, 2] = torch.where(has, zz, blk[:, 2])
            blk[:, 3] = torch.where(has, tid, blk[:, 3])
            out[y0:y1, x0:x1] = blk.view(th, tw, 4)
    return out


def rasterize(glctx, pos: Tensor, tri: Tensor, resolution, ranges=None,
              grad_db: bool = False, tile: int = None, eps: float = 1e-8):
    """nvdiffrast-compatible rasterize. pos: (N,V,4) clip-space; tri: (F,3) int.
    resolution: (H, W). Returns (rast, rast_db) with rast (N,H,W,4)=(u,v,z,tri_id+1).
    rast_db (image-space derivatives, for mipmapping) is unused here -> zeros.

    ``tile`` is the bin size for per-tile triangle culling. The device optima are
    opposite: CPU/MPS is compute-bound so small tiles (more culling) win; CUDA is
    launch-overhead-bound so large tiles win. Default picks per-device (override to tune
    on real hardware — e.g. ~24 was fastest on this CPU)."""
    if pos.dim() == 2:                                                    # (V,4) -> (1,V,4)
        pos = pos[None]
    if tile is None:
        tile = 128 if pos.is_cuda else 32                                # see docstring: device-opposite optima
    H, W = (resolution, resolution) if isinstance(resolution, int) else resolution
    tri = tri.to(torch.long)
    N = pos.shape[0]
    ndc = pos[..., :3] / pos[..., 3:4]                                    # perspective divide (w=1 here)
    # NDC [-1,1] -> pixel centres; y up (row 0 = bottom)
    pix_x = (ndc[..., 0] * 0.5 + 0.5) * W - 0.5
    pix_y = (ndc[..., 1] * 0.5 + 0.5) * H - 0.5
    pix = torch.stack([pix_x, pix_y], dim=-1)                            # (N,V,2)
    z = ndc[..., 2]                                                       # (N,V)
    rast = torch.stack([_rasterize_one(pix[n], z[n], tri, H, W, tile, eps)
                        for n in range(N)], dim=0)                       # (N,H,W,4)
    rast_db = torch.zeros(N, H, W, 4, device=pos.device, dtype=pos.dtype)
    return rast, rast_db


def interpolate(attr: Tensor, rast: Tensor, tri: Tensor, rast_db=None,
                diff_attrs=None):
    """nvdiffrast-compatible barycentric interpolation. attr: (N,V,C) or (V,C);
    rast: (N,H,W,4). Returns (out, out_da); out (N,H,W,C), background pixels = 0.
    out_da (attribute screen derivatives) unused here -> None."""
    if attr.dim() == 2:
        attr = attr[None].expand(rast.shape[0], -1, -1)
    N, Hh, Ww, _ = rast.shape
    C = attr.shape[-1]
    tri = tri.to(torch.long)
    u = rast[..., 0]; v = rast[..., 1]; w2 = 1.0 - u - v                 # (N,H,W); nvdiffrast convention
    tid = rast[..., 3].to(torch.long)                                    # 1-based; 0 = bg
    fg = tid > 0
    face = (tid - 1).clamp(min=0)                                        # (N,H,W), bg->face0 (masked out)
    i0 = tri[face, 0]; i1 = tri[face, 1]; i2 = tri[face, 2]              # (N,H,W)
    bidx = torch.arange(N, device=attr.device).view(N, 1, 1).expand(N, Hh, Ww)
    a0 = attr[bidx, i0]; a1 = attr[bidx, i1]; a2 = attr[bidx, i2]        # (N,H,W,C)
    out = u[..., None] * a0 + v[..., None] * a1 + w2[..., None] * a2     # u*v0 + v*v1 + (1-u-v)*v2
    out = out * fg[..., None].to(out.dtype)                             # bg -> 0
    return out, None


def antialias(color: Tensor, rast: Tensor, pos: Tensor, tri: Tensor,
              topology_hash=None, pos_gradient_boost: float = 1.0):
    """Forward antialiasing. nvdiffrast applies a ~1px analytic blend across silhouette
    edges (its value is mainly the *gradient* it produces for fitting, which inference
    doesn't use). Here we return color unchanged; the downstream composite already
    erodes+feathers coverage edges, so the visible difference is sub-pixel. The parity
    harness quantifies the gap; implement a forward edge blend here only if it matters.
    """
    return color
