"""AU -> LivePortrait expression-keypoint delta (21x3).

A map is an .npz holding `au_names` (n,) and `W` (n, 63) or (n, 21, 3):
delta = sum_i value_i * W_i, reshaped to (21, 3). The same format serves ARKit blendshapes.

Defaults are the fitted maps published at huggingface.co/py-feat/pyfeat-generator-liveportrait-maps
(`default_map_path`): the region-restricted AU map and the symmetric blendshape map, downloaded
once and cached by huggingface_hub. `LIVEPORTRAIT_AU_MAP` / `LIVEPORTRAIT_BS_MAP` (or the `au_map`
argument) point at a local file instead.

Fallback when no map can be loaded (offline, first run): the PROVISIONAL table below. It is NOT a
fitted AU model: it re-uses the hand-tuned retargeting sliders that ship with LivePortrait's own
demo (smile / eyebrow / lip-open) and assigns AUs to the nearest slider.

Units: a fitted map takes a requested CHANGE in py-feat AU intensity on the 0-1 scale, while
the Generate tab's AU sliders run 0-3. `value_scale` converts between them (default 1/3 for a
file map, so a full slider asks for +1.0 AU; override with `LIVEPORTRAIT_AU_SCALE`).
"""
from __future__ import annotations

import os
import warnings

import numpy as np

MAPS_REPO = "py-feat/pyfeat-generator-liveportrait-maps"
MAPS_REVISION = "2215148396f5a5a1a7d27932674386277355b6ae"      # pinned: a map change is a behaviour change
DEFAULT_MAPS = {"au": "au_ridge_cal_region.npz", "blendshape": "bs_sym_split.npz"}


def default_map_path(kind: str = "au") -> str | None:
    """Local path of the published default map ('au' or 'blendshape'), downloading it on first
    use. Returns None (with a warning) if it cannot be fetched, so callers can fall back."""
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(MAPS_REPO, DEFAULT_MAPS[kind], revision=MAPS_REVISION)
    except Exception as exc:                                    # offline, hub error: degrade, don't crash
        warnings.warn(f"could not fetch the default LivePortrait {kind} map from {MAPS_REPO}: {exc}")
        return None

# slider -> [(keypoint, axis, coefficient per slider unit)], copied from LivePortrait's gradio_pipeline.py
_SLIDERS = {
    "smile": [(20, 1, -0.01), (14, 1, -0.02), (17, 1, 0.0065), (17, 2, 0.003),
              (13, 1, -0.00275), (16, 1, -0.00275), (3, 1, -0.0035), (7, 1, -0.0035)],
    "eyebrow_up": [(1, 1, 0.001), (2, 1, -0.001)],
    "eyebrow_down": [(1, 0, 0.001), (2, 0, -0.001), (1, 1, -0.0003), (2, 1, 0.0003)],
    "lip_open": [(19, 1, 0.001), (19, 2, 0.0001), (17, 1, -0.0001)],
}
# AU -> (slider, slider units at AU intensity 1.0). The tab's AU sliders run 0..3.
_AU_TO_SLIDER = {
    "AU01": ("eyebrow_up", 5.0),
    "AU02": ("eyebrow_up", 5.0),
    "AU04": ("eyebrow_down", 10.0),
    "AU06": ("smile", 0.10),
    "AU12": ("smile", 0.43),
    "AU25": ("lip_open", 13.0),
    "AU26": ("lip_open", 40.0),
}


def _default_table():
    names = sorted(_AU_TO_SLIDER)
    W = np.zeros((len(names), 21, 3), np.float32)
    for i, au in enumerate(names):
        slider, gain = _AU_TO_SLIDER[au]
        for kp, axis, coef in _SLIDERS[slider]:
            W[i, kp, axis] += coef * gain
    return names, W


class AUDeltaMap:
    def __init__(self, path: str | None = None, value_scale: float | None = None):
        path = path or os.environ.get("LIVEPORTRAIT_AU_MAP") or default_map_path("au")
        env_scale = os.environ.get("LIVEPORTRAIT_AU_SCALE")
        if value_scale is None and env_scale:
            value_scale = float(env_scale)
        if path:
            with np.load(path, allow_pickle=False) as d:
                self.names = [str(n) for n in d["au_names"]]
                self.W = d["W"].astype(np.float32).reshape(len(self.names), 21, 3)
            self.provisional = False
            self.value_scale = 1.0 / 3.0 if value_scale is None else float(value_scale)
        else:
            self.names, self.W = _default_table()
            self.provisional = True
            self.value_scale = 1.0 if value_scale is None else float(value_scale)
        self._idx = {n: i for i, n in enumerate(self.names)}

    def __call__(self, aus: dict | None, strength: float = 1.0) -> np.ndarray:
        """{AU name: intensity} -> (1, 21, 3) float32 delta. Unknown AUs are ignored."""
        delta = np.zeros((1, 21, 3), np.float32)
        for name, value in (aus or {}).items():
            i = self._idx.get(str(name))
            if i is not None and value:
                delta[0] += float(value) * self.value_scale * float(strength) * self.W[i]
        return delta
