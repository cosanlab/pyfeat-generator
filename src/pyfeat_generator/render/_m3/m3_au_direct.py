#!/usr/bin/env python
"""Best-of pass: muddy A vs curated blendshapes vs DIRECT AU->mesh, per AU (Detectorv2 Δself).

Tests the user's question — use AU directly instead of routing through blendshapes. The owned-rig A
(AU->bs) is the ill-posed inverse of bs->au (muddy). py-feat's au_to_mesh_pls is a forward AU->mesh
map (coef[:20] @ d_au = mesh delta), no inversion. Procrustes-align the canonical delta to each source
mesh, render, measure. Keep the validated winner per AU.

    source scripts/nvdiffrast_env.sh && /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_au_direct.py
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import kornia
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_edit_sharp import render_textured, V, TESS
from pyfeat_generator.editor import Editor
from pyfeat_generator.pyfeat_io import PyFeatExtractor, AU_COLUMNS

from pyfeat_generator.render.resources import find_pyfeat_resource
SCALE = 1.5


# COEF_AU / MEAN_CANON come from py-feat's au_to_mesh PLS. Loaded lazily (PEP 562) so
# importing this module for `umeyama` alone (the live MPS composite path) does NOT require
# the v2 npz to be present — only the AU-direct scripts that use them trigger the load.
_AM = None


def __getattr__(name):
    global _AM
    if name in ("COEF_AU", "MEAN_CANON"):
        if _AM is None:
            _AM = np.load(find_pyfeat_resource("au_to_mesh_pls_v2.npz"))
        if name == "COEF_AU":
            return _AM["coef"][:20].astype(np.float32)            # (20,1434) AU -> mesh(478*3)
        return _AM["mean_aligned_mesh"].astype(np.float32)        # (478,3)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def umeyama(X, Y):
    """align X->Y: return s,R such that Y ~ s*(X@R.T)+t (apply to a delta: s*delta@R.T)."""
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    S = (Yc.T @ Xc) / len(X)
    U, D, Vt = np.linalg.svd(S)
    d = np.sign(np.linalg.det(U @ Vt)); Dm = np.diag([1, 1, d])
    R = U @ Dm @ Vt
    s = (D * np.array([1, 1, d])).sum() / (Xc ** 2).sum() * len(X)
    return s, R

