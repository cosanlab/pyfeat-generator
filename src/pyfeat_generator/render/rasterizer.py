"""Differentiable rasterizer wrapper (spec §8; needed Stage 3+, not for geometry-only M0–M2).

Thin interface over nvdiffrast (exact forward + analytic-AA boundary gradients — the perf/quality
path) or PyTorch3D (soft raster — easier prototyping & wider basin for fitting). Build behind this
seam so the two are swappable. At INFERENCE no gradients are needed → strip AA/grad machinery.
"""
from __future__ import annotations

from torch import Tensor


class Rasterizer:
    def __init__(self, backend: str = "nvdiffrast", image_size: int = 256):
        assert backend in {"nvdiffrast", "pytorch3d"}
        self.backend = backend
        self.image_size = image_size
        # TODO: init nvdiffrast context or pytorch3d rasterizer

    def render(self, verts_clip: Tensor, faces: Tensor, uv: Tensor, texture: Tensor) -> Tensor:
        """deformed mesh + UV texture → coarse render (B,3,H,W). Differentiable w.r.t. verts/texture."""
        # nvdiffrast: rasterize → interpolate(uv) → texture(sample) → antialias  (AA = silhouette grads)
        raise NotImplementedError
