"""Rasterizer backend dispatcher — import this as ``dr`` instead of ``nvdiffrast.torch``.

    from pyfeat_generator.render import dr
    rast, _ = dr.rasterize(dr.RasterizeCudaContext(), pos, tri, (H, W))

Selection (override with env ``AU_RASTER_BACKEND`` = nvdiffrast | metal | torch):
  * ``nvdiffrast`` — fast CUDA path / oracle. Auto on CUDA when nvdiffrast imports.
  * ``metal``      — fused Metal compute kernel (torch.mps.compile_shader). Auto on
    Apple Silicon (MPS) when the torch build exposes compile_shader. Fastest Mac path.
  * ``torch``      — pure-PyTorch tile-binned backend (torch_raster). Device-agnostic
    fallback (CPU, or MPS without compile_shader). Slow but always works.

All backends produce the SAME rast/interpolate output (parity is the acceptance gate:
metal == torch == nvdiffrast). On a non-CUDA machine nvdiffrast is never imported.
"""
from __future__ import annotations

import os


def _select() -> str:
    pref = os.environ.get("AU_RASTER_BACKEND", "auto").lower()
    if pref in ("nvdiffrast", "metal", "torch"):
        return pref
    try:                                            # auto
        import torch
        if torch.cuda.is_available():
            import importlib
            importlib.import_module("nvdiffrast.torch")
            return "nvdiffrast"
    except Exception:
        pass
    try:
        import torch
        if torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"):
            return "metal"
    except Exception:
        pass
    return "torch"


BACKEND = _select()

if BACKEND == "nvdiffrast":
    import nvdiffrast.torch as _nv
    rasterize = _nv.rasterize
    interpolate = _nv.interpolate
    antialias = _nv.antialias
    RasterizeCudaContext = _nv.RasterizeCudaContext
    RasterizeGLContext = getattr(_nv, "RasterizeGLContext", _nv.RasterizeCudaContext)
elif BACKEND == "metal":
    from . import metal_raster as _m
    rasterize = _m.rasterize
    interpolate = _m.interpolate
    antialias = _m.antialias
    RasterizeCudaContext = _m.RasterizeCudaContext
    RasterizeGLContext = _m.RasterizeGLContext
else:
    from . import torch_raster as _tr
    BACKEND = "torch"
    rasterize = _tr.rasterize
    interpolate = _tr.interpolate
    antialias = _tr.antialias
    RasterizeCudaContext = _tr.RasterizeCudaContext
    RasterizeGLContext = _tr.RasterizeGLContext
