"""Stateful per-stream live editing — stabilizes the mouth across frames.

The stateless `FaceEditor.edit_frame` re-detects every frame, so the inner-lip ring (which
drives the mouth mask + teeth) wobbles frame-to-frame; that jitter is the main artifact in the
live mouth. `LiveEditSession` holds the previous frame's mesh and EMA-smooths the lip landmarks
before the edit, so the mouth opening is steady. Single-face (the webcam case); multi-face
identity matching is a later concern.
"""
from __future__ import annotations

import numpy as np
import torch

from pyfeat_generator.render._m3.m3_mouth_interior import RING   # inner-lip ring driving the mask
from pyfeat_generator.render._m3.m3_mouth_transfer import mouth_open_score   # widest-opening teeth capture


class LiveEditSession:
    def __init__(self, editor, alpha_min: float = 0.18, alpha_max: float = 0.95,
                 gate_lo: float = 0.003, gate_hi: float = 0.02):
        """editor: a built FaceEditor. The lip ring is smoothed with a MOTION-GATED EMA: per-landmark
        the blend weight ramps from alpha_min (steady — kills sub-pixel jitter) to alpha_max
        (responsive — no lag on real mouth motion) as its frame-to-frame motion grows from gate_lo to
        gate_hi (normalized chip coords). This removes the flicker without the lag a fixed EMA adds."""
        self.ed = editor
        self.alpha_min, self.alpha_max = float(alpha_min), float(alpha_max)
        self.gate_lo, self.gate_hi = float(gate_lo), float(gate_hi)
        self._prev_mesh: np.ndarray | None = None   # last smoothed mesh478 (single-face path)
        self._teeth_ref = None                       # enroll-once (chip[0,1], raw mesh) of the widest opening
        self._best_open = 0.045                      # min inner-lip aperture worth capturing teeth from
        # ---- multi-face per-identity (edit_multi): IOU tracking + per-slot history ----
        self._tracks: dict[int, list] = {}           # slot -> last bbox (for IOU matching)
        self._next_slot = 0                          # monotonic id for newly-appeared faces
        self._slot_prev: dict[int, np.ndarray] = {}  # per-slot smoothed mesh (mouth EMA)
        self._slot_teeth: dict[int, tuple] = {}      # per-slot enrolled real-teeth ref
        self._slot_best: dict[int, float] = {}       # per-slot widest-opening score

    def reset(self) -> None:
        self._prev_mesh = None
        self._teeth_ref = None
        self._best_open = 0.045
        self._tracks = {}
        self._next_slot = 0
        self._slot_prev = {}
        self._slot_teeth = {}
        self._slot_best = {}

    def _ema_ring(self, mesh: np.ndarray, prev: np.ndarray | None):
        """Motion-gated EMA on the inner-lip ring only -> (smoothed_mesh, new_prev). Pass everything
        else through (jitter is mouth-only; smoothing the whole face would lag head motion)."""
        if prev is None or prev.shape != mesh.shape:
            return mesh, mesh.copy()
        out = mesh.copy()
        cur, pr = mesh[RING], prev[RING]
        mag = np.linalg.norm(cur - pr, axis=1, keepdims=True)         # per-landmark motion
        t = np.clip((mag - self.gate_lo) / (self.gate_hi - self.gate_lo), 0.0, 1.0)
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * t  # steady when still, snappy when moving
        out[RING] = alpha * cur + (1.0 - alpha) * pr
        return out, out.copy()

    def smooth_mouth(self, mesh: np.ndarray) -> np.ndarray:
        out, self._prev_mesh = self._ema_ring(mesh, self._prev_mesh)
        return out

    @staticmethod
    def _iou(a, b) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    def _track(self, boxes):
        """Assign a stable slot id to each detected bbox by greedy IOU match to the previous frame
        (cheap tracking — good for a dyad where people keep their positions). New faces get a fresh id."""
        used, slots = set(), []
        for b in boxes:
            best, best_iou = None, 0.3                                # min IOU to count as the same person
            for s, pb in self._tracks.items():
                if s in used:
                    continue
                i = self._iou(b, pb)
                if i > best_iou:
                    best_iou, best = i, s
            if best is None:
                best = self._next_slot
                self._next_slot += 1
            used.add(best)
            slots.append(best)
        self._tracks = {s: b for s, b in zip(slots, boxes)}
        live = set(slots)                                            # forget history for faces that left
        for d in (self._slot_prev, self._slot_teeth, self._slot_best):
            for s in [k for k in d if k not in live]:
                d.pop(s, None)
        return slots

    @torch.no_grad()
    def edit(self, frame_rgb, *, expression=None, aus=None, strength=0.6, mouth_mode="inpaint_v6", blendshapes=None):
        """Edit the single best-detected face with a temporally-smoothed mouth. Mirrors
        FaceEditor.edit_frame's single-face path but stabilizes the lip ring first."""
        from feat.utils.image_operations import extract_face_square_pad_torch
        from pyfeat_generator.face_editor_util import paste_back
        ed = self.ed
        ed._ensure_detect()

        img = np.asarray(frame_rgb)
        frame255 = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32, device=ed.device)[None]
        frame = frame255[0] / 255.0

        dets = ed._rf(frame255)
        faces = list(dets[0]) if dets and dets[0] is not None else []
        if not faces:
            self._prev_mesh = None          # face lost -> drop history so re-acquire has no lag
            return img.astype(np.uint8)
        best = max(faces, key=lambda d: d[4])[:4]

        bb = torch.tensor([best], dtype=torch.float32, device=ed.device)
        chip, affine = extract_face_square_pad_torch(frame[None], bb, face_size=256, expand_bbox=1.2)
        chip = chip.clamp(0, 1)
        chip_u8 = (chip[0] * 255).round().to(torch.uint8).cpu().numpy().transpose(1, 2, 0)

        feats = ed._ext.multitask_on_chips(chip_u8.transpose(2, 0, 1)[None])
        au = feats["au"][0]
        raw = feats["mesh478"][0].astype(np.float32)
        mesh = self.smooth_mouth(raw)                                       # <- stabilize the mouth
        pose = feats["pose"][0][:3].astype(np.float32)

        # Enroll-once real teeth: capture the person's own mouth interior at the widest natural opening
        # (raw mesh matches the chip pixels). composite_freq uses it only when mouth_mode == "real".
        score = mouth_open_score(raw)
        if score > self._best_open:
            self._best_open = score
            self._teeth_ref = (chip[0].clone(), torch.as_tensor(raw, device=ed.device))

        edited_u8, cov_mask = ed.edit_chip(
            chip_u8, mesh, au, pose,
            expression=expression, aus=aus, strength=strength, mouth_mode=mouth_mode,
            mouth_tight=True, teeth_ref=self._teeth_ref, blendshapes=blendshapes, return_mask=True,
        )
        ed_t = torch.tensor(edited_u8.transpose(2, 0, 1) / 255., dtype=torch.float32, device=ed.device)
        out = paste_back(frame, ed_t, cov_mask, affine[0])
        return (out.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    @torch.no_grad()
    def edit_multi(self, frame_rgb, edits_by_slot, *, max_faces=4, min_score=0.9):
        """Per-identity live edit: detect up to `max_faces` (by area), IOU-track them to stable slots,
        and edit each with edits_by_slot[str(slot)] (a {expression/aus/blendshapes/strength/mouth_mode}
        dict) — faces without an assigned edit pass through untouched. Returns
        (edited_frame_uint8, [{'bbox':[x1,y1,x2,y2], 'slot':int}, ...]). Each slot keeps its own mouth
        EMA + real-teeth enrollment, so per-person stability/teeth match the single-face path."""
        from feat.utils.image_operations import extract_face_square_pad_torch
        from pyfeat_generator.face_editor_util import paste_back
        ed = self.ed
        ed._ensure_detect()
        edits_by_slot = edits_by_slot or {}

        img = np.asarray(frame_rgb)
        frame255 = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32, device=ed.device)[None]
        frame = frame255[0] / 255.0

        dets = ed._rf(frame255)
        faces = [f for f in (dets[0] if dets and dets[0] is not None else []) if float(f[4]) >= min_score]
        if not faces:
            self._tracks = {}                                       # all gone -> drop tracks (next face is "new")
            return img.astype(np.uint8), []
        faces = sorted(faces, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]), reverse=True)[:max_faces]
        boxes = [[float(f[0]), float(f[1]), float(f[2]), float(f[3])] for f in faces]
        slots = self._track(boxes)

        out = frame
        result = []
        for bbox, slot in zip(boxes, slots):
            result.append({"bbox": bbox, "slot": slot})
            edit = edits_by_slot.get(str(slot)) or edits_by_slot.get(slot)
            if not edit or not (edit.get("expression") or edit.get("aus") or edit.get("blendshapes")):
                continue                                            # no (real) edit -> pass through unedited (a no-op edit would hit _aus(None) -> 500)
            bb = torch.tensor([bbox], dtype=torch.float32, device=ed.device)
            chip, affine = extract_face_square_pad_torch(frame[None], bb, face_size=256, expand_bbox=1.2)
            chip = chip.clamp(0, 1)
            chip_u8 = (chip[0] * 255).round().to(torch.uint8).cpu().numpy().transpose(1, 2, 0)
            feats = ed._ext.multitask_on_chips(chip_u8.transpose(2, 0, 1)[None])
            au = feats["au"][0]
            raw = feats["mesh478"][0].astype(np.float32)
            mesh, self._slot_prev[slot] = self._ema_ring(raw, self._slot_prev.get(slot))   # per-slot mouth EMA
            pose = feats["pose"][0][:3].astype(np.float32)
            sc = mouth_open_score(raw)                              # per-slot real-teeth enrollment
            if sc > self._slot_best.get(slot, 0.045):
                self._slot_best[slot] = sc
                self._slot_teeth[slot] = (chip[0].clone(), torch.as_tensor(raw, device=ed.device))
            edited_u8, cov_mask = ed.edit_chip(
                chip_u8, mesh, au, pose,
                expression=edit.get("expression"), aus=edit.get("aus"), blendshapes=edit.get("blendshapes"),
                strength=float(edit.get("strength", 0.6)), mouth_mode=edit.get("mouth_mode", "inpaint_v6"),
                mouth_tight=True, teeth_ref=self._slot_teeth.get(slot), return_mask=True,
            )
            ed_t = torch.tensor(edited_u8.transpose(2, 0, 1) / 255., dtype=torch.float32, device=ed.device)
            out = paste_back(out, ed_t, cov_mask, affine[0])
        return (out.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8), result
