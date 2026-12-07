"""LivePortraitSession — live expression editing rendered with LivePortrait (experimental).

Self-reenactment: every frame is its own source. Per face and per frame:
crop -> appearance + motion extractors -> add an AU-driven delta to the expression keypoints
-> stitching -> warping -> SPADE decoder (512x512) -> paste back.

Same call surface as `LiveEditSession` (`edit`, `edit_multi`, `reset`) so pyfeat-live's Generate
tab can swap renderers without other changes. `mouth_mode` and `blendshapes` are accepted and
ignored (they belong to the mesh renderer).

Setup (nothing is downloaded automatically yet):
LivePortrait's inference code (MIT) is vendored in `_lp/`. Model files are downloaded from the
Hugging Face Hub on first use (see assets.py); these optional variables point at local copies:

  LIVEPORTRAIT_WEIGHTS  directory holding `base_models/` and `retargeting_models/`
  LIVEPORTRAIT_COREML   Apple Silicon: directory with the .mlpackage models
  LIVEPORTRAIT_AU_MAP   optional local .npz AU->delta map; default is the published map (see au_map.py)

RetinaFace runs only to acquire faces and every `reanchor_every` frames; between anchors the
crop is held fixed, which also keeps it free of detector jitter.

Two execution modes:
  serial     everything in this process, one frame at a time (~46 ms/frame on an M5 Max).
  pipelined  Apple Silicon only: four stage processes across GPU / Neural Engine / CPU
             (see pipeline.py; ~27 ms/frame, ~90 ms latency). Used automatically when the
             Core ML stage models are present. Callers get the benefit only by keeping several
             frames in flight through `submit()`, which returns a Future.
"""
from __future__ import annotations

import contextlib
import os
import queue
import threading
import warnings
from concurrent.futures import Future

import numpy as np
import torch

from . import assets
from .au_map import AUDeltaMap, default_map_path

# Preset fallbacks for callers that pass `expression=` instead of `aus=` (AU intensities, 0..3).
_PRESETS = {
    "smile": {"AU06": 2.5, "AU12": 3.0, "AU25": 2.0},
    "disgust": {"AU04": 2.0, "AU09": 3.0, "AU10": 2.5},
    "surprise": {"AU01": 2.5, "AU02": 2.5, "AU26": 2.5},
}
_MOTION_KEYS = ("pitch", "yaw", "roll", "t", "exp", "scale", "kp")


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    return "cpu"


class LivePortraitSession:
    def __init__(self, editor=None, *, device: str | None = None, repo: str | None = None,
                 weights: str | None = None, coreml_dir: str | None = None, au_map: str | None = None,
                 reanchor_every: int = 15, crop_scale: float = 2.0, crop_shift_y: float = -0.04,
                 box_smoothing: float = 0.5, pipeline: bool | str = "auto", run_on_gpu=None,
                 motion_units: str = "CPU_ONLY"):
        """editor: optional FaceEditor; only its RetinaFace detector is shared (never its renderer).
        crop_scale / crop_shift_y place the LivePortrait crop from a RetinaFace box: the square
        side is `crop_scale * max(w, h)` and its centre is shifted by `crop_shift_y * side`.
        pipeline: "auto" (pipelined when possible), True (require it) or False (serial).
        run_on_gpu: optional `fn -> result` hook used for RetinaFace in pipelined mode, so a host
        that funnels all in-process torch work through one thread (pyfeat-live) can keep doing so."""
        self.device = device or (getattr(editor, "device", None) or _pick_device())
        self._editor = editor
        self._rf = None
        self.reanchor_every = max(1, int(reanchor_every))
        self.crop_scale, self.crop_shift_y = float(crop_scale), float(crop_shift_y)
        self.box_smoothing = float(box_smoothing)
        self.au_map = AUDeltaMap(au_map)
        # Optional ARKit-blendshape map (same .npz layout as the AU map; values are 0-1 blendshape units).
        bs_path = os.environ.get("LIVEPORTRAIT_BS_MAP") or default_map_path("blendshape")
        self.bs_map = AUDeltaMap(bs_path, value_scale=float(os.environ.get("LIVEPORTRAIT_BS_SCALE", "1.0"))) if bs_path else None
        # `repo` is accepted for backward compatibility and ignored: the code is vendored in `_lp/`.
        self._weights = weights or os.environ.get("LIVEPORTRAIT_WEIGHTS")
        if self._weights and not assets.weights_ok(self._weights):
            raise RuntimeError(f"LIVEPORTRAIT_WEIGHTS={self._weights} lacks base_models/ or retargeting_models/")
        try:
            self._weights = self._weights or assets.weights_dir()
        except Exception as exc:
            raise RuntimeError(f"could not download the LivePortrait weights from {assets.WEIGHTS_REPO}: {exc}") from exc
        self._coreml_dir = coreml_dir or os.environ.get("LIVEPORTRAIT_COREML")
        if not self._coreml_dir and self.device == "mps":
            try:
                self._coreml_dir = assets.coreml_dir()
            except Exception as exc:                 # no Core ML models -> slower serial torch path
                warnings.warn(f"could not download the Core ML models from {assets.COREML_REPO}: {exc}")
        self._run_on_gpu = run_on_gpu or (lambda fn: fn())
        self._w = None                               # serial-mode models, loaded on first serial use
        self._mask = None
        self._pipe = None
        self._jobs: queue.Queue = queue.Queue()
        self._reset_state()
        if pipeline and self._pipeline_possible():
            self._start_pipeline(motion_units)
        elif pipeline is True:
            raise RuntimeError("pipelined mode needs Apple MPS, coremltools and the Core ML stage models "
                               "(see assets.py; tools/export_liveportrait_coreml.py rebuilds them)")

    # ------------------------------------------------------------------ pipelined mode
    def _pipeline_possible(self) -> bool:
        from .pipeline import coreml_assets_ok
        if not (torch.backends.mps.is_available() and self.device == "mps" and coreml_assets_ok(self._coreml_dir)):
            return False
        try:
            import coremltools  # noqa: F401
        except Exception:
            return False
        return True

    def _start_pipeline(self, motion_units):
        from .pipeline import LivePortraitPipeline
        self._pipe = LivePortraitPipeline(self._weights, self._coreml_dir, on_result=self._on_chip,
                                          on_failure=self._on_pipe_failure, motion_units=motion_units)
        self._pipe.wait_ready()
        self._feeder = threading.Thread(target=self._feed, name="liveportrait-feed", daemon=True)
        self._feeder.start()

    @property
    def pipelined(self) -> bool:
        return self._pipe is not None and self._pipe.alive

    def _feed(self):
        """Single ordered consumer of submitted frames: anchor/track, crop, push chips into the pipeline."""
        import cv2  # noqa: F401  (import here so a missing cv2 fails the job, not the thread start)
        while True:
            job = self._jobs.get()
            if job is None:
                return
            if job == "reset":
                self._reset_state()
                continue
            img, edit_for, max_faces, min_score, fut = job
            try:
                faces, work = self._plan(img, edit_for, max_faces, min_score)
                if not work or not self.pipelined:
                    out = img
                    for crop, delta in work:             # pipeline gone -> finish this frame serially
                        out = self._edit_face(out, img, crop, delta)
                    fut.set_result((out, faces))
                    continue
                state = {"img": img, "faces": faces, "work": work, "outs": [None] * len(work),
                         "left": len(work), "fut": fut}
                for k, (crop, _delta) in enumerate(work):
                    self._pipe.submit(self._chip(img, crop), work[k][1], (state, k))
            except Exception as exc:                     # noqa: BLE001 - report to the caller, keep feeding
                if not fut.done():
                    fut.set_exception(exc)

    def _on_chip(self, tag, out512, pose):
        state, k = tag
        state["outs"][k] = out512
        state["left"] -= 1
        if state["left"]:
            return
        try:
            out = state["img"]
            for (crop, _d), edited in zip(state["work"], state["outs"]):
                out = self._paste(out, edited, crop)
            state["fut"].set_result((out, state["faces"]))
        except Exception as exc:                         # noqa: BLE001
            if not state["fut"].done():
                state["fut"].set_exception(exc)

    def _on_pipe_failure(self, exc):
        self._pipe = None                                # later frames fall back to the serial path

    def close(self) -> None:
        """Stop the stage processes (pipelined mode). Safe to call more than once."""
        pipe, self._pipe = self._pipe, None
        if pipe is not None:
            self._jobs.put(None)
            pipe.close()

    # ------------------------------------------------------------------ models
    def _ensure_serial(self):
        if self._w is None:
            self._load_models(self._weights, self._coreml_dir)

    def _paste_mask(self):
        if self._mask is None:
            import cv2
            m = cv2.imread(os.path.join(os.path.dirname(__file__), "_lp", "utils", "resources", "mask_template.png"), cv2.IMREAD_COLOR)
            self._mask = m.astype(np.float32) / 255.0
        return self._mask

    def _load_models(self, weights, coreml_dir):
        from ._lp.config.inference_config import InferenceConfig
        from ._lp.live_portrait_wrapper import LivePortraitWrapper

        dev = self.device
        cfg = InferenceConfig(
            checkpoint_F=os.path.join(weights, "base_models", "appearance_feature_extractor.pth"),
            checkpoint_M=os.path.join(weights, "base_models", "motion_extractor.pth"),
            checkpoint_G=os.path.join(weights, "base_models", "spade_generator.pth"),
            checkpoint_W=os.path.join(weights, "base_models", "warping_module.pth"),
            checkpoint_S=os.path.join(weights, "retargeting_models", "stitching_retargeting_module.pth"),
            flag_force_cpu=(dev == "cpu"), flag_use_half_precision=(dev != "cpu"),
        )
        w = self._w = LivePortraitWrapper(cfg)
        self._dev = w.device                       # 'mps', 'cuda:0' or 'cpu' as the wrapper resolved it
        self._stitch = w.stitching_retargeting_module["stitching"].cpu().float()

        if self._dev == "mps":
            # MPS: fp16 autocast is not applied by the wrapper; the stock mask Conv3d is pathologically slow.
            from .mps_opt import optimize_warping_for_mps
            self._warp = optimize_warping_for_mps(w.warping_module, half=True)
            self._warp_dtype = torch.float16
            self._ac = lambda: torch.autocast("mps", dtype=torch.float16)
        elif self._dev.startswith("cuda"):
            self._warp, self._warp_dtype = w.warping_module, torch.float32
            self._ac = lambda: torch.autocast("cuda", dtype=torch.float16)
        else:
            self._warp, self._warp_dtype = w.warping_module, torch.float32
            self._ac = contextlib.nullcontext

        self._cm_spade = self._cm_motion = None
        if self._dev == "mps" and coreml_dir:
            try:
                import coremltools as ct
                cu = ct.ComputeUnit.CPU_AND_GPU
                sp, mo = (os.path.join(coreml_dir, n) for n in ("spade_fp16.mlpackage", "motion_fp32.mlpackage"))
                if os.path.isdir(sp):
                    self._cm_spade = ct.models.MLModel(sp, compute_units=cu)
                if os.path.isdir(mo):
                    self._cm_motion = ct.models.MLModel(mo, compute_units=cu)
            except Exception:                       # coremltools missing/unsupported -> stay on torch
                self._cm_spade = self._cm_motion = None

    @property
    def backend(self) -> dict:
        au = "provisional" if self.au_map.provisional else "file"
        if self.pipelined:
            return {"mode": "pipelined", "device": "mps+ane+cpu", "decoder": "coreml", "motion": "coreml-fp32", "au_map": au}
        if self._w is None:
            return {"mode": "serial", "device": self.device, "loaded": False, "au_map": au}
        return {"mode": "serial", "device": self._dev,
                "decoder": "coreml" if self._cm_spade is not None else "torch",
                "motion": "coreml-fp32" if self._cm_motion is not None else "torch-fp32", "au_map": au}

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Forget tracks and crops. In pipelined mode this is ordered with the submitted frames."""
        if self.pipelined:
            self._jobs.put("reset")
        else:
            self._reset_state()

    def _reset_state(self) -> None:
        self._frame_i = 0
        self._tracks: dict[int, list] = {}          # slot -> last detected bbox [x1,y1,x2,y2]
        self._crops: dict[int, tuple] = {}          # slot -> (origin_x, origin_y, side) crop square
        self._next_slot = 0

    # ------------------------------------------------------------------ detection / tracking
    def _detect(self, img: np.ndarray, min_score: float):
        if self._rf is None:
            if self._editor is not None:
                self._editor._ensure_detect()
                self._rf = self._editor._rf
            else:
                from feat.face_detectors.Retinaface.Retinaface_test import Retinaface
                self._rf = Retinaface(device=self.device)
        rf_dev = getattr(self._rf, "device", self.device)
        frame255 = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).to(rf_dev).float()[None]
        dets = self._run_on_gpu(lambda: self._rf(frame255))
        faces = [f for f in (dets[0] if dets and dets[0] is not None else []) if float(f[4]) >= min_score]
        return [[float(f[0]), float(f[1]), float(f[2]), float(f[3])] for f in faces], [float(f[4]) for f in faces]

    @staticmethod
    def _iou(a, b) -> float:
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    def _crop_from_box(self, b):
        side = max(b[2] - b[0], b[3] - b[1]) * self.crop_scale
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0 + self.crop_shift_y * side
        return (cx - side / 2.0, cy - side / 2.0, side)

    def _anchor(self, boxes):
        """Greedy-IOU match detections to existing slots (same rule as LiveEditSession) and refresh
        each slot's crop square; a re-anchored crop is blended with the old one to avoid a pop."""
        used, slots = set(), []
        for b in boxes:
            best, best_iou = None, 0.3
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
        crops = {}
        for s, b in zip(slots, boxes):
            new = self._crop_from_box(b)
            old = self._crops.get(s)
            if old is not None:
                a = self.box_smoothing
                new = tuple(a * o + (1 - a) * n for o, n in zip(old, new))
            crops[s] = new
        self._tracks = dict(zip(slots, boxes))
        self._crops = crops
        return slots

    # ------------------------------------------------------------------ per-face render
    def _motion(self, x, xnp):
        if self._cm_motion is not None:
            v = torch.from_numpy(next(iter(self._cm_motion.predict({"image": xnp}).values())).astype(np.float32))
        else:                                          # fp32 on purpose: AU edits are small deltas on exp
            with torch.no_grad():
                d = self._w.motion_extractor(x)
            v = torch.cat([d[k].float().reshape(1, -1) for k in _MOTION_KEYS], dim=1).cpu()
        from ._lp.utils.camera import headpose_pred_to_degree
        ki = {"pitch": v[:, 0:66], "yaw": v[:, 66:132], "roll": v[:, 132:198], "t": v[:, 198:201],
              "exp": v[:, 201:264].reshape(1, 21, 3), "scale": v[:, 264:265], "kp": v[:, 265:328].reshape(1, 21, 3)}
        for k in ("pitch", "yaw", "roll"):
            ki[k] = headpose_pred_to_degree(ki[k])[:, None]
        return ki

    @torch.no_grad()
    def _render_chip(self, chip_u8: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """256x256x3 uint8 face crop + (1,21,3) exp delta -> 512x512x3 uint8 edited crop."""
        w, dev = self._w, self._dev
        xnp = np.ascontiguousarray((chip_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
        x = torch.from_numpy(xnp).to(dev)
        with self._ac():
            fs = w.appearance_feature_extractor(x)
        ki = self._motion(x, xnp)
        x_s = w.transform_keypoint(ki)
        kd = dict(ki)
        kd["exp"] = ki["exp"] + torch.from_numpy(delta)
        x_d = w.transform_keypoint(kd)
        dl = self._stitch(torch.cat([x_s.reshape(1, -1), x_d.reshape(1, -1)], dim=1))
        x_d = x_d + dl[:, :63].reshape(1, 21, 3)
        x_d[..., :2] += dl[:, 63:65].reshape(1, 1, 2)
        wd = self._warp_dtype
        ctx = contextlib.nullcontext if wd == torch.float16 else self._ac
        with ctx():
            wf = self._warp(fs.to(wd), kp_source=x_s.to(dev, wd), kp_driving=x_d.to(dev, wd))["out"]
        if self._cm_spade is not None:
            o = next(iter(self._cm_spade.predict({"feature": wf.float().cpu().numpy()}).values()))[0]
            return np.ascontiguousarray((np.clip(o, 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0))
        with self._ac():
            o = w.spade_generator(feature=wf.float())
        return (o[0].float().clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    @staticmethod
    def _chip(src: np.ndarray, crop) -> np.ndarray:
        """Axis-aligned square crop -> 256x256x3 uint8 (area-averaged when shrinking, reflect-padded)."""
        import cv2
        ox, oy, side = crop
        s = 256.0 / side
        m_in = np.array([[s, 0, -ox * s], [0, s, -oy * s]], np.float32)
        return cv2.warpAffine(src, m_in, (256, 256), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)

    def _paste(self, out: np.ndarray, edited: np.ndarray, crop) -> np.ndarray:
        """Warp the edited crop and LivePortrait's feather mask back into the frame and alpha-blend."""
        import cv2
        ox, oy, side = crop
        h, w = out.shape[:2]
        k = side / float(edited.shape[0])
        m_out = np.array([[k, 0, ox], [0, k, oy]], np.float32)
        inter = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
        mask = self._paste_mask()
        if mask.shape[0] != edited.shape[0]:
            mask = cv2.resize(mask, edited.shape[1::-1])
        warped = cv2.warpAffine(edited, m_out, (w, h), flags=inter)
        wmask = cv2.warpAffine(mask, m_out, (w, h), flags=inter)
        return (wmask * warped + (1.0 - wmask) * out).astype(np.uint8)

    def _edit_face(self, out: np.ndarray, src: np.ndarray, crop, delta: np.ndarray) -> np.ndarray:
        """Serial path for one face: crop -> render in this process -> paste."""
        self._ensure_serial()
        return self._paste(out, self._render_chip(self._chip(src, crop), delta), crop)

    def _delta(self, expression=None, aus=None, strength=0.6, blendshapes=None):
        if not aus and not blendshapes and expression:
            aus = _PRESETS.get(expression)
        delta = self.au_map(aus, strength)
        if blendshapes and self.bs_map is not None:
            delta = delta + self.bs_map(blendshapes, strength)
        return delta

    # ------------------------------------------------------------------ public API
    def submit(self, frame_rgb, edits_by_slot, *, max_faces=4, min_score=0.9) -> Future:
        """Queue one frame; the Future resolves to (edited_frame_uint8, [{'bbox', 'slot'}, ...]).
        Frames are processed in submission order. In pipelined mode several frames can be in
        flight at once — that is where the speed-up comes from; in serial mode the work is done
        before this returns."""
        edits_by_slot = edits_by_slot or {}
        img = np.ascontiguousarray(np.asarray(frame_rgb)[..., :3]).astype(np.uint8)
        fut: Future = Future()
        edit_for = lambda slot, first: edits_by_slot.get(str(slot)) or edits_by_slot.get(slot)   # noqa: E731
        if self.pipelined:
            self._jobs.put((img, edit_for, max_faces, min_score, fut))
        else:
            try:
                fut.set_result(self._run_serial(img, edit_for, max_faces, min_score))
            except Exception as exc:                     # noqa: BLE001
                fut.set_exception(exc)
        return fut

    def edit_multi(self, frame_rgb, edits_by_slot, *, max_faces=4, min_score=0.9):
        """Per-identity live edit, same contract as LiveEditSession.edit_multi: returns
        (edited_frame_uint8, [{'bbox': [x1,y1,x2,y2], 'slot': int}, ...]); slots without an
        assigned edit pass through untouched. Blocking; use `submit` to overlap frames."""
        return self.submit(frame_rgb, edits_by_slot, max_faces=max_faces, min_score=min_score).result()

    def edit(self, frame_rgb, *, expression=None, aus=None, strength=0.6, mouth_mode=None, blendshapes=None):
        """Edit the largest tracked face. Returns the edited frame (HxWx3 uint8)."""
        img = np.ascontiguousarray(np.asarray(frame_rgb)[..., :3]).astype(np.uint8)
        edit = {"expression": expression, "aus": aus, "strength": strength, "blendshapes": blendshapes}
        edit_for = lambda slot, first: edit if slot == first else None                           # noqa: E731
        if self.pipelined:
            fut: Future = Future()
            self._jobs.put((img, edit_for, 1, 0.5, fut))
            return fut.result()[0]
        return self._run_serial(img, edit_for, 1, 0.5)[0]

    # ------------------------------------------------------------------ stills / animation (stateless)
    # No tracking and no crop smoothing: every call detects (or is given boxes) and renders in this
    # process on the serial path, so results do not depend on any stream that may be running.
    @staticmethod
    def _as_rgb(frame_rgb) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(frame_rgb)[..., :3]).astype(np.uint8)

    def detect_faces(self, frame_rgb, min_score: float = 0.9):
        """[{'bbox': [x1,y1,x2,y2], 'score': s}, ...] sorted left-to-right (same contract as FaceEditor.detect_faces)."""
        boxes, scores = self._detect(self._as_rgb(frame_rgb), min_score)
        return sorted(({"bbox": b, "score": sc} for b, sc in zip(boxes, scores)), key=lambda d: d["bbox"][0])

    def edit_faces(self, frame_rgb, face_edits):
        """Edit specific faces with per-face params (same contract as FaceEditor.edit_frame_faces): each entry is
        {bbox, expression, aus, blendshapes, strength}; `mouth_mode` is accepted and ignored. Faces not listed, and
        entries whose edit is empty, are left untouched. Returns the edited frame (HxWx3 uint8)."""
        img = self._as_rgb(frame_rgb)
        out = img
        for fe in face_edits or []:
            box = fe.get("bbox")
            if not box or len(box) < 4:
                continue
            delta = self._delta(fe.get("expression"), fe.get("aus"), float(fe.get("strength", 0.6)), fe.get("blendshapes"))
            if np.any(delta):
                out = self._edit_face(out, img, self._crop_from_box([float(v) for v in box[:4]]), delta)
        return out

    def _still_boxes(self, img, max_faces, min_score):
        boxes, _ = self._detect(img, min_score)
        return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)[:max_faces]

    def edit_image(self, frame_rgb, *, expression=None, aus=None, strength=0.6, mouth_mode=None, blendshapes=None,
                   max_faces: int = 4, min_score: float = 0.5):
        """Stateless edit of a still: the same edit on every detected face (largest `max_faces`)."""
        img = self._as_rgb(frame_rgb)
        edit = {"expression": expression, "aus": aus, "blendshapes": blendshapes, "strength": strength}
        return self.edit_faces(img, [{**edit, "bbox": b} for b in self._still_boxes(img, max_faces, min_score)])

    def animate(self, frame_rgb, strengths, *, expression=None, aus=None, blendshapes=None, mouth_mode=None,
                max_faces: int = 4, min_score: float = 0.5):
        """Yield one edited frame per value in `strengths` (faces are detected once, so the crop is steady)."""
        img = self._as_rgb(frame_rgb)
        boxes = self._still_boxes(img, max_faces, min_score)
        edit = {"expression": expression, "aus": aus, "blendshapes": blendshapes}
        for st in strengths:
            yield self.edit_faces(img, [{**edit, "strength": float(st), "bbox": b} for b in boxes])

    def _plan(self, img, edit_for, max_faces, min_score):
        """Track/anchor faces for this frame -> (faces for the caller, [(crop, delta), ...] to render)."""
        if self._frame_i % self.reanchor_every == 0 or not self._tracks:
            boxes, _ = self._detect(img, min_score)
            boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)[:max_faces]
            if not boxes:
                self._tracks, self._crops = {}, {}
                self._frame_i = 0                       # keep looking every frame until a face appears
                return [], []
            self._anchor(boxes)
        self._frame_i += 1
        faces, work = [], []
        slots = list(self._tracks)
        for slot in slots:
            faces.append({"bbox": self._tracks[slot], "slot": slot})
            edit = edit_for(slot, slots[0])
            if not edit:
                continue
            delta = self._delta(edit.get("expression"), edit.get("aus"), float(edit.get("strength", 0.6)), edit.get("blendshapes"))
            if np.any(delta):                           # nothing to change -> leave the pixels alone
                work.append((self._crops[slot], delta))
        return faces, work

    def _run_serial(self, img, edit_for, max_faces, min_score):
        faces, work = self._plan(img, edit_for, max_faces, min_score)
        out = img
        for crop, delta in work:
            out = self._edit_face(out, img, crop, delta)
        return out, faces
