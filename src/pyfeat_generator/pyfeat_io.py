"""Wrapper around py-feat 2.0 (frozen) — THE feature extractor for the whole pipeline.

py-feat 2.0 is TWO models (confirmed against the local checkout, /home/ljchang/Github/py-feat):
  - **Detectorv2** (ConvNeXt V2 multitask): 20 AUs, emotion, valence/arousal, gaze, head pose,
    478 mesh (`mesh_{x,y,z}_*`), identity (512-d ArcFace/FaceNet). Models pulled from Hugging Face.
  - **MPDetector** (MediaPipe FaceLandmarker): 478 mesh + the **52 ARKit blendshapes** + bbox.

Sourcing decision (spec §3.2): **AUs (primary control) come from Detectorv2; the geometry+blendshape
pair comes from MPDetector** — same MediaPipe origin, so mesh and blendshapes are mutually consistent
(required for the owned 478-rig, which learns its basis from blendshape↔mesh pairs). Gaze/pose from
Detectorv2. (Detectorv2 also predicts a 478 mesh; whether to use it vs MPDetector's is a Phase-0
comparison — default to MPDetector for blendshape consistency.)

Batched inference is fast (~1 fps/img CPU in smoke test; ~400 fps batched on Blackwell), so extraction
is never the streaming bottleneck and distillation over VoxCeleb2 is cheap. py-feat is FROZEN (no
gradients). Also (separately, never as judge) the cycle diagnostic — spec §7.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- exact schema (from the local py-feat 2.0.2 checkout) ---
AU_COLUMNS = [  # Detectorv2 — 20 AUs
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU11", "AU12",
    "AU14", "AU15", "AU17", "AU20", "AU23", "AU24", "AU25", "AU26", "AU28", "AU43",
]
POSE_COLUMNS = ["Pitch", "Yaw", "Roll"]
GAZE_COLUMNS = ["gaze_pitch", "gaze_yaw"]
ARKIT_BLENDSHAPES = [  # MPDetector — 52 ARKit-style (order = MediaPipe FaceLandmarker)
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
    "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight", "tongueOut",
]


@dataclass
class Features:
    au: np.ndarray            # (20,)  AU intensities (Detectorv2) — PRIMARY control signal
    blendshape: np.ndarray    # (52,)  ARKit (MPDetector) — owned-rig basis + Phase-0 Check 4
    gaze: np.ndarray          # (2,)   gaze_pitch, gaze_yaw (Detectorv2)
    headpose: np.ndarray      # (3,)   Pitch, Yaw, Roll (Detectorv2)
    mesh478: np.ndarray       # (478,3) MediaPipe mesh (MPDetector by default; see sourcing note)
    identity: np.ndarray      # (512,) ArcFace embedding (Detectorv2)
    emotion: np.ndarray


class PyFeatExtractor:
    """Frozen. Wraps Detectorv2 + MPDetector. The feature source AND (separately) the cycle diagnostic."""

    def __init__(self, device: str = "cuda", mesh_source: str = "mp"):
        self.device = device
        self.mesh_source = mesh_source     # "mp" (blendshape-consistent) | "v2"
        self._d2 = None
        self._mp = None

    def _lazy(self):
        if self._d2 is None:
            from feat import Detectorv2
            from feat.MPDetector import MPDetector
            self._d2 = Detectorv2(device=self.device)
            self._mp = MPDetector(device=self.device)

    def load_v2(self):
        """Detectorv2 only (the fast chip path doesn't need MPDetector)."""
        if self._d2 is None:
            from feat import Detectorv2
            self._d2 = Detectorv2(device=self.device)
        return self._d2

    def multitask_on_chips(self, chips_uint8) -> dict:
        """FAST PATH: pre-aligned v2.5 chips (N,3,256,256) uint8 RGB → full feature dict.

        One Detectorv2 multitask forward gives AU/emotion/VA/gaze/pose/mesh478/blendshapes;
        identity_detector gives ArcFace. Bypasses RetinaFace + frame-coordinate inversion, so
        it saturates the GPU (≥400 fps batched on Blackwell). Outputs are in the model's native
        chip space (mesh478 in [0,1] over the chip) — exactly what we want as geometry targets.
        """
        import torch
        det = self.load_v2()
        with torch.inference_mode():
            x = torch.as_tensor(np.ascontiguousarray(chips_uint8), device=self.device).float() / 255.0
            out = det.multitask(x)
            emb = det.identity_detector.forward(x) if det.identity_detector is not None else None

        def npy(a):
            return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)

        feats = {
            "au": npy(out.au), "emotion": npy(out.emotion),
            "valence": npy(out.valence)[:, None], "arousal": npy(out.arousal)[:, None],
            "gaze": npy(out.gaze), "pose": npy(out.pose),
            "mesh478": npy(out.mesh478), "blendshapes": npy(out.blendshapes),
            "au_names": list(out.au_names),
        }
        if emb is not None:
            feats["identity"] = npy(emb)
        return feats

    def extract_batch(self, image_paths: list[str]) -> list[Features]:
        """Batched extraction — the fast path. Use for preprocessing/distillation.

        Runs both detectors and stitches per-face: AU/gaze/pose/identity from Detectorv2,
        blendshapes (+mesh, default) from MPDetector.
        """
        self._lazy()
        f2 = self._d2.detect(image_paths, data_type="image")
        fm = self._mp.detect(image_paths, data_type="image")
        # TODO: align faces across the two Fex frames by frame/bbox, then per row:
        #   au = f2[AU_COLUMNS]; gaze = f2[GAZE_COLUMNS]; pose = f2[POSE_COLUMNS]; identity = f2[id cols]
        #   blendshape = fm[ARKIT_BLENDSHAPES]
        #   mesh478 = (fm mesh if mesh_source=="mp" else f2[mesh_* ]).reshape(478,3)
        raise NotImplementedError

    def __call__(self, image_path) -> Features:
        return self.extract_batch([image_path])[0]

    def reextract_aus(self, image) -> np.ndarray:
        """Cycle-consistency DIAGNOSTIC only (spec §7). Never the training objective or sole metric."""
        return self(image).au
