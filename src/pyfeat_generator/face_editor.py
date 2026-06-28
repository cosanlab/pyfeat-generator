"""FaceEditor — stable inference facade over the expression-edit pipeline.

Internals (generator, composite_freq, mouth modes) may change; this surface does not.
The renderer lives in pyfeat_generator.render._m3 (moved from scripts/ in Task 3).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch


class FaceEditor:
    """Stable public API for single-chip expression editing.

    Parameters
    ----------
    device : str or None
        Torch device string. Auto-selects MPS > CUDA > CPU when None.
    detector : optional
        Shared py-feat Detectorv2 instance (dependency injection). Used by
        edit_frame (Task 2); unused in this task.
    models_dir : str or None
        Optional local directory containing model weight files. When a file is
        found there it is used directly; otherwise weights are fetched from
        HuggingFace Hub using the pinned repo/revision in ``model_manifest.json``.
        The pinned weight set (generator, inpaint, pls, rig) is fully governed
        by the model manifest — individual filename overrides are not supported.
    """

    def __init__(self, device=None, detector=None, models_dir="models"):
        self.device = device or (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )
        self.detector = detector          # DI: shared Detectorv2, used by edit_frame

        from pyfeat_generator.models import resolve_weight
        from pyfeat_generator.render._m3.m3_expression_renderer import ExpressionRenderer
        self._R = ExpressionRenderer(
            device=self.device,
            generator=resolve_weight("generator", models_dir),
            pls=resolve_weight("pls", models_dir),
            rig=resolve_weight("rig", models_dir),
        )
        self._R.models_dir = os.path.dirname(resolve_weight("inpaint", models_dir))

    @torch.no_grad()
    def edit_chip(self, chip_u8, mesh478, source_aus, pose=None, *, expression=None,
                  aus=None, strength=0.6, mouth_mode="inpaint_v6", restore=False,
                  mouth_tight=False, teeth_ref=None, blendshapes=None, return_mask=False):
        """Edit a single aligned 256x256 face chip.

        Parameters
        ----------
        chip_u8 : array-like, shape (256, 256, 3), dtype uint8
            Source face chip in HWC uint8 format.
        mesh478 : array-like, shape (478, 3)
            MediaPipe 478-point mesh in chip pixel coordinates.
        source_aus : array-like, shape (20,)
            Detected AU vector for the source chip.
        pose : array-like, shape (3,) or None
            Head pose (pitch, yaw, roll). Only the first 3 values are used.
        expression : str or None
            Preset name ("smile", "disgust", "surprise") for the edit.
        aus : dict or None
            AU edit dict (alternative to expression preset).
        strength : float
            Edit strength multiplier.
        mouth_mode : str
            Mouth rendering mode passed to composite_freq.
        restore : bool
            Accepted for API compatibility; CodeFormer restoration is wired in a
            later task and is currently a no-op.
        return_mask : bool
            When True, also return the feathered coverage mask as a torch tensor
            (1, 256, 256) float[0,1] on self.device, suitable for paste_back.

        Returns
        -------
        np.ndarray, shape (256, 256, 3), dtype uint8
            Edited face chip in HWC uint8 format.
            When return_mask=True, returns (img_u8, cov_mask) where cov_mask is a
            (1, 256, 256) float tensor on self.device.
        """
        chip = torch.tensor(
            np.asarray(chip_u8).transpose(2, 0, 1)[None] / 255.,
            dtype=torch.float32, device=self.device,
        )
        result = self._R.composite_freq(
            chip,
            np.asarray(mesh478, np.float32)[None],
            np.asarray(source_aus, np.float32)[None],
            None if pose is None else np.asarray(pose, np.float32)[:3][None],
            expression=expression, aus=aus, strength=strength, mouth_mode=mouth_mode,
            mouth_tight=mouth_tight, teeth_ref=teeth_ref, blendshapes=blendshapes, return_mask=return_mask,
        )
        if return_mask:
            out, cov_mask = result
            img_u8 = (
                out[0].detach().float().cpu().permute(1, 2, 0).numpy() * 255
            ).clip(0, 255).astype(np.uint8)
            return img_u8, cov_mask[0]   # cov_mask[0] is (1,256,256) on self.device
        return (
            result[0].detach().float().cpu().permute(1, 2, 0).numpy() * 255
        ).clip(0, 255).astype(np.uint8)

    def _ensure_detect(self):
        """Lazy-initialize RetinaFace detector and feature extractor."""
        if getattr(self, "_rf", None) is None:
            from feat.face_detectors.Retinaface.Retinaface_test import Retinaface
            from pyfeat_generator.pyfeat_io import PyFeatExtractor
            self._rf = Retinaface(device=self.device)
            self._ext = self.detector or PyFeatExtractor(device=self.device)

    @torch.no_grad()
    def edit_frame(self, frame_rgb, source_aus=None, *, aus=None, expression=None,
                   strength=0.6, mouth_mode="inpaint_v6", restore=False, max_faces=None, blendshapes=None):
        """Edit EVERY detected face in a full RGB frame: detect -> for each face
        crop -> infer -> edit_chip -> paste-back. All faces get the same edit.

        Parameters
        ----------
        frame_rgb : array-like, shape (H, W, 3), dtype uint8
            Full input frame in HWC RGB uint8 format.
        source_aus : array-like or None
            Pre-computed AU vector (unused; reserved for future injection).
        aus : dict or None
            AU edit dict (alternative to expression preset).
        expression : str or None
            Preset name ("smile", "disgust", "surprise") for the edit.
        strength : float
            Edit strength multiplier.
        mouth_mode : str
            Mouth rendering mode.
        restore : bool
            Accepted for API compatibility; currently a no-op.
        max_faces : int or None
            If set, edit only the N largest faces (by bbox area). None = all faces.

        Returns
        -------
        np.ndarray, shape (H, W, 3), dtype uint8
            Full frame with every detected face edited and pasted back in.
            Returns the original frame unchanged if no face is detected.
        """
        from feat.utils.image_operations import extract_face_square_pad_torch
        from pyfeat_generator.face_editor_util import paste_back
        self._ensure_detect()

        img = np.asarray(frame_rgb)
        # Build float frame tensor (3,H,W) and 0-255 batch tensor (1,3,H,W) for RetinaFace
        frame255 = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32, device=self.device)[None]
        frame = frame255[0] / 255.0

        # Detect ALL faces with RetinaFace
        dets = self._rf(frame255)
        faces = list(dets[0]) if dets and dets[0] is not None else []
        if not faces:
            return img.astype(np.uint8)
        if max_faces is not None and len(faces) > max_faces:           # keep the N largest by bbox area
            faces = sorted(faces, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]), reverse=True)[:max_faces]

        # Crop each face from the ORIGINAL frame; paste each edit onto the accumulating output.
        out = frame
        for face in faces:
            bb = torch.tensor([face[:4]], dtype=torch.float32, device=self.device)
            chip, affine = extract_face_square_pad_torch(frame[None], bb, face_size=256, expand_bbox=1.2)
            chip = chip.clamp(0, 1)                                    # (1,3,256,256)
            chip_u8 = (chip[0] * 255).round().to(torch.uint8).cpu().numpy().transpose(1, 2, 0)  # (256,256,3) HWC

            feats = self._ext.multitask_on_chips(chip_u8.transpose(2, 0, 1)[None])  # NCHW input
            au = feats["au"][0]
            mesh = feats["mesh478"][0].astype(np.float32)
            pose = feats["pose"][0][:3].astype(np.float32)

            edited_u8, cov_mask = self.edit_chip(
                chip_u8, mesh, au, pose,
                expression=expression, aus=aus, strength=strength,
                mouth_mode=mouth_mode, blendshapes=blendshapes, return_mask=True,
            )
            ed_t = torch.tensor(edited_u8.transpose(2, 0, 1) / 255., dtype=torch.float32, device=self.device)
            out = paste_back(out, ed_t, cov_mask, affine[0])

        return (out.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    @torch.no_grad()
    def detect_faces(self, frame_rgb, min_score=0.9):
        """Detect faces; return [{'bbox':[x1,y1,x2,y2], 'score':s}, ...] sorted left-to-right (stable
        order for a per-face picker). RetinaFace's own threshold is low (~0.5), so weak/false
        detections come through — `min_score` drops them. Geometry only — no editing."""
        self._ensure_detect()
        img = np.asarray(frame_rgb)
        frame255 = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32, device=self.device)[None]
        dets = self._rf(frame255)
        faces = [f for f in (dets[0] if dets and dets[0] is not None else []) if float(f[4]) >= min_score]
        boxes = [{"bbox": [float(f[0]), float(f[1]), float(f[2]), float(f[3])], "score": float(f[4])} for f in faces]
        boxes.sort(key=lambda d: d["bbox"][0])                      # left-to-right
        return boxes

    @torch.no_grad()
    def edit_frame_faces(self, frame_rgb, face_edits):
        """Edit specific faces with PER-FACE params (the selective multi-person path). Each entry:
        {bbox:[x1,y1,x2,y2], expression, aus, blendshapes, strength, mouth_mode}. Faces not listed are
        left untouched. Mirrors edit_frame's crop->infer->edit_chip->paste, but per face."""
        from feat.utils.image_operations import extract_face_square_pad_torch
        from pyfeat_generator.face_editor_util import paste_back
        self._ensure_detect()
        img = np.asarray(frame_rgb)
        frame255 = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32, device=self.device)[None]
        frame = frame255[0] / 255.0
        out = frame
        for fe in face_edits:
            # An empty edit (no expression, no AUs, no blendshapes) means "leave this face as-is".
            # This is the transient when the UI switches control modes before any slider is set;
            # without it, composite_freq's _aus() would raise on expression=None and 500 the request.
            if not fe.get("expression") and not fe.get("aus") and not fe.get("blendshapes"):
                continue
            bb = torch.tensor([fe["bbox"][:4]], dtype=torch.float32, device=self.device)
            chip, affine = extract_face_square_pad_torch(frame[None], bb, face_size=256, expand_bbox=1.2)
            chip = chip.clamp(0, 1)
            chip_u8 = (chip[0] * 255).round().to(torch.uint8).cpu().numpy().transpose(1, 2, 0)
            feats = self._ext.multitask_on_chips(chip_u8.transpose(2, 0, 1)[None])
            au = feats["au"][0]
            mesh = feats["mesh478"][0].astype(np.float32)
            pose = feats["pose"][0][:3].astype(np.float32)
            edited_u8, cov_mask = self.edit_chip(
                chip_u8, mesh, au, pose,
                expression=fe.get("expression"), aus=fe.get("aus"), blendshapes=fe.get("blendshapes"),
                strength=float(fe.get("strength", 0.6)), mouth_mode=fe.get("mouth_mode", "inpaint_v6"),
                return_mask=True,
            )
            ed_t = torch.tensor(edited_u8.transpose(2, 0, 1) / 255., dtype=torch.float32, device=self.device)
            out = paste_back(out, ed_t, cov_mask, affine[0])
        return (out.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    def edit_mesh(self, aus=None, blendshapes=None, strength=0.6):
        """Geometry-only: a (478,3) mesh edited from the neutral rig by AUs (PLS) or
        blendshapes — no generator/composite (for Mesh mode). AUs take precedence.

        Parameters
        ----------
        aus : dict or None
            {AU name: value}; the PLS co-activated edit applied from neutral.
        blendshapes : array-like (52,) or None
            ARKit blendshape coefficients (used only when ``aus`` is falsy).
        strength : float
            Scales the AU/blendshape magnitudes.

        Returns
        -------
        np.ndarray, shape (478, 3), float32 — the edited canonical mesh.
        """
        ed = self._R.ed
        if aus:
            scaled = {k: float(v) * strength for k, v in aus.items()}
            source = np.zeros(len(ed.au_idx), np.float32)
            return (ed.neutral + ed._pls_marginal(source, scaled, None)).astype(np.float32)
        if blendshapes is not None:
            return ed.reconstruct(np.asarray(blendshapes, np.float32) * strength).astype(np.float32)
        return ed.neutral.astype(np.float32)
