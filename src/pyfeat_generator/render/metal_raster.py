"""Metal-kernel rasterizer for Apple Silicon (MPS), via torch.mps.compile_shader.

A single fused Metal compute kernel does the forward rasterize -> (tri_id, u, v, z),
operating directly on the MPS tensors the rest of the pipeline already uses (no copies,
no second framework, no build system). interpolate/antialias are reused from
torch_raster (plain torch, MPS-native) — only rasterize needs the kernel.

Design (deliberately simple for a first prototype; our mesh is ~900 tris, occlusion-free):
  one GPU thread per OUTPUT PIXEL, each looping over all triangles and keeping the
  nearest covering one. Same per-pixel argmin logic as torch_raster, so output is
  bit-parity by construction (validate with scripts/m3_metal_parity.py). It's a single
  kernel launch — no python loop / per-tile launch overhead — which is what makes it
  fast on MPS vs the pure-torch backend. (Per-tile binning inside the kernel is a later
  optimization once parity + correctness are confirmed on a Mac.)

nvdiffrast conventions matched (same as torch_raster): pos clip-space (N,V,4), w-divide;
NDC->pixel centres with row 0 at the bottom; rast=(u,v,z,tri_id+1); u weights v0, v
weights v1; nearest = smallest NDC z.

NOTE (verify on Mac): the dispatch grid is taken from the FIRST tensor argument's
numel() (documented compile_shader behavior). If a given torch build needs an explicit
threads=/group_size= kwarg, adjust `_dispatch` below — it's the one place that knows the
launch convention.
"""
from __future__ import annotations

import torch
from torch import Tensor

# interpolate/antialias/context are plain-torch and MPS-native — reuse them verbatim.
from .torch_raster import (  # noqa: F401
    interpolate, antialias, RasterizeContext, RasterizeCudaContext, RasterizeGLContext,
)

__all__ = [
    "RasterizeContext", "RasterizeCudaContext", "RasterizeGLContext",
    "rasterize", "interpolate", "antialias", "available", "ensure_compiled",
]

_SHADER = r"""
#include <metal_stdlib>
using namespace metal;

// One thread per output pixel. Grid = N*H*W (numel of the first arg, u_out).
kernel void raster_nearest(
    device float*       u_out   [[buffer(0)]],   // [N*H*W]  FIRST arg -> sets the grid size
    device float*       v_out   [[buffer(1)]],
    device float*       z_out   [[buffer(2)]],
    device float*       t_out   [[buffer(3)]],
    device const float* pix     [[buffer(4)]],   // [N*V*2]  pixel-space vertex xy (row 0 = bottom)
    device const float* zee     [[buffer(5)]],   // [N*V]    NDC depth per vertex
    device const int*   tri     [[buffer(6)]],   // [F*3]    triangle vertex indices
    constant int&       N       [[buffer(7)]],
    constant int&       V       [[buffer(8)]],
    constant int&       F       [[buffer(9)]],
    constant int&       H       [[buffer(10)]],
    constant int&       W       [[buffer(11)]],
    constant float&     eps     [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    int total = N * H * W;
    if ((int)gid >= total) return;
    int n   = (int)gid / (H * W);
    int rem = (int)gid % (H * W);
    int r   = rem / W;
    int c   = rem % W;
    float px = (float)c;                 // pixel-centre coords; vertices are in the same pixel space
    float py = (float)r;

    device const float* P = pix + (long)n * V * 2;
    device const float* Z = zee + (long)n * V;

    float best_z = 1e30f;
    int   best_f = -1;
    float bu = 0.0f, bv = 0.0f;

    for (int f = 0; f < F; ++f) {
        int i0 = tri[f*3+0], i1 = tri[f*3+1], i2 = tri[f*3+2];
        float ax = P[i0*2], ay = P[i0*2+1];
        float bx = P[i1*2], by = P[i1*2+1];
        float cx = P[i2*2], cy = P[i2*2+1];
        float area = (bx-ax)*(cy-ay) - (by-ay)*(cx-ax);
        if (fabs(area) < eps) continue;                       // drop degenerate faces
        float inv = 1.0f / area;
        float w0 = ((bx-px)*(cy-py) - (by-py)*(cx-px)) * inv; // weight of v0  (== rast u)
        float w1 = ((cx-px)*(ay-py) - (cy-py)*(ax-px)) * inv; // weight of v1  (== rast v)
        float w2 = ((ax-px)*(by-py) - (ay-py)*(bx-px)) * inv; // weight of v2
        if (w0 >= -eps && w1 >= -eps && w2 >= -eps) {
            float zz = w0*Z[i0] + w1*Z[i1] + w2*Z[i2];
            if (zz < best_z) { best_z = zz; best_f = f; bu = w0; bv = w1; }  // strict < -> lowest f wins ties (== argmin)
        }
    }
    if (best_f >= 0) {
        u_out[gid] = bu; v_out[gid] = bv; z_out[gid] = best_z; t_out[gid] = (float)(best_f + 1);
    } else {
        u_out[gid] = 0.0f; v_out[gid] = 0.0f; z_out[gid] = 0.0f; t_out[gid] = 0.0f;
    }
}
"""

_LIB = None


def available() -> bool:
    try:
        return torch.backends.mps.is_available()
    except Exception:
        return False


def ensure_compiled():
    """Compile the shader once (lazy). Raises if not on a Metal/MPS build."""
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SHADER)
    return _LIB


def _dispatch(lib, u, v, z, t, pix, zee, tri, N, V, F, H, W, eps):
    # Grid is inferred from the first tensor arg's numel() (== N*H*W). If your torch
    # build instead requires an explicit launch size, add it here (e.g. threads=u.numel()).
    lib.raster_nearest(u, v, z, t, pix, zee, tri, N, V, F, H, W, float(eps))


def rasterize(glctx, pos: Tensor, tri: Tensor, resolution, ranges=None,
              grad_db: bool = False, eps: float = 1e-8):
    """nvdiffrast-compatible rasterize on MPS. pos: (N,V,4) clip-space; tri: (F,3) int.
    Returns (rast, rast_db); rast (N,H,W,4)=(u,v,z,tri_id+1). rast_db -> zeros."""
    if pos.dim() == 2:
        pos = pos[None]
    H, W = (resolution, resolution) if isinstance(resolution, int) else resolution
    N, Vn = pos.shape[0], pos.shape[1]
    Fn = tri.shape[0]
    dev = pos.device

    ndc = pos[..., :3] / pos[..., 3:4]                                    # w-divide (w=1 here)
    pix_x = (ndc[..., 0] * 0.5 + 0.5) * W - 0.5
    pix_y = (ndc[..., 1] * 0.5 + 0.5) * H - 0.5                           # row 0 = bottom (y=-1)
    pix = torch.stack([pix_x, pix_y], dim=-1).contiguous().to(torch.float32).reshape(-1)   # (N*V*2,)
    zee = ndc[..., 2].contiguous().to(torch.float32).reshape(-1)         # (N*V,)
    trif = tri.to(torch.int32).contiguous().reshape(-1)                  # (F*3,)

    P = N * H * W
    u = torch.empty(P, device=dev, dtype=torch.float32)                  # first arg -> grid = N*H*W
    v = torch.empty(P, device=dev, dtype=torch.float32)
    z = torch.empty(P, device=dev, dtype=torch.float32)
    t = torch.empty(P, device=dev, dtype=torch.float32)

    _dispatch(ensure_compiled(), u, v, z, t, pix, zee, trif, N, Vn, Fn, H, W, eps)
    torch.mps.synchronize()

    rast = torch.stack([u, v, z, t], dim=-1).reshape(N, H, W, 4)
    rast_db = torch.zeros(N, H, W, 4, device=dev, dtype=pos.dtype)
    return rast, rast_db
