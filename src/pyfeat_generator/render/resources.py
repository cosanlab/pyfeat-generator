"""Locate py-feat resource files (tessellation, PLS maps, region maps) without
hardcoding a machine-specific path.

The pipeline reads a few static assets that ship inside py-feat's ``resources/``
dir (e.g. ``canonical_face_tessellation.json``, ``au_to_mesh_pls_v2.npz``). The
CUDA box used an absolute ``/home/ljchang/Github/py-feat/...`` path; that doesn't
exist on a Mac. Resolve generically instead: installed ``feat`` package first,
then common local checkouts. Only the resource file is needed — no ``feat`` import
is required for the rasterizer/generator path.
"""
from __future__ import annotations

import os

# Local py-feat checkouts to probe, in order (the original CUDA-box path last).
_CHECKOUTS = (
    os.path.expanduser("~/Github/py-feat"),
    "/home/ljchang/Github/py-feat",
)


def find_pyfeat_resource(filename: str) -> str:
    """Return a path to ``<py-feat>/feat/resources/<filename>``.

    Tries the installed ``feat`` package, then local checkouts. Returns the last
    candidate even if absent, so the caller surfaces a clear FileNotFoundError
    naming the file actually needed."""
    try:
        import feat
        p = os.path.join(os.path.dirname(feat.__file__), "resources", filename)
        if os.path.exists(p):
            return p
    except Exception:
        pass
    p = None
    for root in _CHECKOUTS:
        p = os.path.join(root, "feat", "resources", filename)
        if os.path.exists(p):
            return p
    return p
