"""Multi-process LivePortrait pipeline for Apple Silicon.

One 256x256 face chip + a (1,21,3) expression delta goes in; the edited 512x512 chip comes out
a few stages later. Each stage is its own process so the three processors really overlap:

    encoders  appearance (Core ML, Neural Engine) + motion (Core ML fp32) + keypoints/stitching
    warp      warping module (torch MPS, fp16, mask Conv3d rewritten)            -> GPU
    head      SPADE fc + 6 middle blocks (Core ML)                               -> Neural Engine
    tail      SPADE upsampling blocks + image conv (Core ML)                     -> GPU

Why processes and not threads: the warp is hundreds of small Python-dispatched torch ops and
coremltools' `predict` holds the GIL, so threads in one interpreter starve each other (measured:
17 ms warp -> 50-4000 ms). Hand-offs are 1-deep shared-memory slots, which gives back-pressure.

Throughput is set by the slowest stage (~27 ms on an M5 Max); latency is the sum of the stages
(~90 ms), so this trades latency for frame rate compared with the ~46 ms serial path.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from multiprocessing import shared_memory

import numpy as np

COREML_MODELS = ("appearance_fp16", "motion_fp32", "spade_head_fp16", "spade_tail_u8_fp16")


def coreml_assets_ok(coreml_dir: str | None) -> bool:
    return bool(coreml_dir) and all(os.path.isdir(os.path.join(coreml_dir, n + ".mlpackage")) for n in COREML_MODELS)


class _Edge:
    """1-deep hand-off of one float32 array plus a small picklable meta dict."""

    def __init__(self, ctx, shape):
        self.shape = tuple(shape)
        self._owner = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)) * 4)
        self.name = self._owner.name
        self.q = ctx.Queue(maxsize=1)
        self.empty = ctx.Semaphore(1)

    def __getstate__(self):
        d = self.__dict__.copy()
        for k in ("_owner", "_shm", "arr"):
            d.pop(k, None)
        return d

    def attach(self):
        self._shm = shared_memory.SharedMemory(name=self.name)
        self.arr = np.ndarray(self.shape, np.float32, buffer=self._shm.buf)
        return self

    def put(self, arr, meta):
        self.empty.acquire()
        self.arr[...] = arr
        self.q.put(meta)

    def get(self, parent_pid=None):
        """Blocks; returns (None, None) on the shutdown sentinel or if the parent process is gone."""
        while True:
            try:
                meta = self.q.get(timeout=1.0)
            except queue.Empty:
                if parent_pid is not None and os.getppid() != parent_pid:
                    return None, None
                continue
            if meta is None:
                return None, None
            a = self.arr.copy()
            self.empty.release()
            return a, meta

    def close(self):
        self.q.put(None)

    def unlink(self):
        try:
            self._owner.close()
            self._owner.unlink()
        except Exception:
            pass


def _first(d):
    return next(iter(d.values()))


def _lp_path(repo):
    if repo not in sys.path:
        sys.path.insert(0, repo)


def _load_lp_module(cfg, name, ckpt, device):
    """Load one LivePortrait module (not the whole wrapper) so each process holds only what it runs."""
    import yaml
    _lp_path(cfg["repo"])
    from src.utils.helper import load_model
    with open(os.path.join(cfg["repo"], "src", "config", "models.yaml")) as f:
        model_config = yaml.safe_load(f)
    return load_model(os.path.join(cfg["weights"], ckpt), model_config, device, name)


def _coreml(cfg, name, units):
    import coremltools as ct
    return ct.models.MLModel(os.path.join(cfg["coreml"], name + ".mlpackage"), compute_units=getattr(ct.ComputeUnit, units))


def keypoints_from_motion(v, delta, stitch, cams):
    """Raw motion-extractor vector (1,328) + exp delta -> (x_s, x_d) float32 arrays (1,21,3).
    Mirrors LivePortraitWrapper.transform_keypoint + stitching; delta is additive on raw exp."""
    import torch
    headpose_pred_to_degree, get_rotation_matrix = cams
    v = torch.from_numpy(np.asarray(v, np.float32))
    pitch, yaw, roll = (headpose_pred_to_degree(v[:, a:a + 66])[:, None] for a in (0, 66, 132))
    t, exp, scale, kp = v[:, 198:201], v[:, 201:264].reshape(1, 21, 3), v[:, 264:265], v[:, 265:328].reshape(1, 21, 3)
    rot = get_rotation_matrix(pitch, yaw, roll)
    base = kp @ rot

    def place(e):
        x = (base + e) * scale[..., None]
        x[:, :, 0:2] += t[:, None, 0:2]
        return x

    x_s, x_d = place(exp), place(exp + torch.from_numpy(np.asarray(delta, np.float32)))
    with torch.no_grad():
        dl = stitch(torch.cat([x_s.reshape(1, -1), x_d.reshape(1, -1)], dim=1))
    x_d = x_d + dl[:, :63].reshape(1, 21, 3)
    x_d[..., :2] += dl[:, 63:65].reshape(1, 1, 2)
    return x_s.numpy(), x_d.numpy(), {"t": t.numpy()[0], "scale": float(scale), "roll": float(roll)}


def _p_encoders(cfg, e_in, e_out, ready, ppid):
    _lp_path(cfg["repo"])
    from src.utils.camera import get_rotation_matrix, headpose_pred_to_degree
    stitch = _load_lp_module(cfg, "stitching_retargeting_module", "retargeting_models/stitching_retargeting_module.pth", "cpu")["stitching"].float()
    app = _coreml(cfg, "appearance_fp16", "CPU_AND_NE")
    mot = _coreml(cfg, "motion_fp32", cfg["motion_units"])
    e_in.attach(), e_out.attach()
    z = np.zeros(e_in.shape, np.float32)
    for _ in range(3):
        app.predict({"image": z}), mot.predict({"image": z})
    ready.set()
    while True:
        x, meta = e_in.get(ppid)
        if meta is None:
            break
        x_s, x_d, pose = keypoints_from_motion(_first(mot.predict({"image": x})), meta["delta"], stitch,
                                               (headpose_pred_to_degree, get_rotation_matrix))
        e_out.put(_first(app.predict({"image": x})), {"id": meta["id"], "x_s": x_s, "x_d": x_d, "pose": pose})
    e_out.close()


def _p_warp(cfg, e_in, e_out, ready, ppid):
    import torch
    from .mps_opt import optimize_warping_for_mps
    wm = optimize_warping_for_mps(_load_lp_module(cfg, "warping_module", "base_models/warping_module.pth", "mps"), half=True)
    e_in.attach(), e_out.attach()

    @torch.no_grad()
    def run(fs, x_s, x_d):
        h = torch.float16
        out = wm(torch.from_numpy(fs).to("mps", h), kp_source=torch.from_numpy(x_s).to("mps", h),
                 kp_driving=torch.from_numpy(x_d).to("mps", h))["out"]
        return out.float().cpu().numpy()

    k0 = np.zeros((1, 21, 3), np.float32)
    for _ in range(6):
        run(np.zeros(e_in.shape, np.float32), k0, k0)
    ready.set()
    while True:
        fs, meta = e_in.get(ppid)
        if meta is None:
            break
        e_out.put(run(fs, meta["x_s"], meta["x_d"]), {"id": meta["id"], "pose": meta["pose"]})
    e_out.close()


def _p_head(cfg, e_in, e_out, ready, ppid):
    m = _coreml(cfg, "spade_head_fp16", cfg["head_units"])
    e_in.attach(), e_out.attach()
    z = np.zeros(e_in.shape, np.float32)
    for _ in range(4):
        m.predict({"feature": z})
    ready.set()
    while True:
        wf, meta = e_in.get(ppid)
        if meta is None:
            break
        e_out.put(np.concatenate([_first(m.predict({"feature": wf})), wf], axis=1), meta)   # (1, 512+256, 64, 64)
    e_out.close()


def _p_tail(cfg, e_in, e_out, ready, ppid):
    m = _coreml(cfg, "spade_tail_u8_fp16", "CPU_AND_GPU")
    e_in.attach(), e_out.attach()
    z = np.zeros(e_in.shape, np.float32)
    for _ in range(4):
        m.predict({"h": z[:, :512], "feature": z[:, 512:]})
    ready.set()
    while True:
        x, meta = e_in.get(ppid)
        if meta is None:
            break
        e_out.put(_first(m.predict({"h": x[:, :512], "feature": x[:, 512:]})), meta)       # (512, 512, 3), 0..255
    e_out.close()


class LivePortraitPipeline:
    """Start the four stage processes; `submit()` chips, receive results on a callback thread.

    on_result(tag, out512_uint8, pose) is called in submission order from a background thread.
    on_failure(exc) is called once if a stage process dies."""

    def __init__(self, repo: str, weights: str, coreml_dir: str, on_result, on_failure=None,
                 motion_units: str = "CPU_ONLY", head_units: str = "CPU_AND_NE"):
        self._cfg = {"repo": repo, "weights": weights, "coreml": coreml_dir,
                     "motion_units": motion_units, "head_units": head_units}
        self._on_result, self._on_failure = on_result, on_failure
        self._tags: dict[int, object] = {}
        self._next_id = 0
        self._lock = threading.Lock()
        self._closed = False
        ctx = mp.get_context("spawn")
        self._edges = [_Edge(ctx, s) for s in ((1, 3, 256, 256), (1, 32, 16, 64, 64), (1, 256, 64, 64),
                                               (1, 768, 64, 64), (512, 512, 3))]
        e = self._edges
        stages = ((_p_encoders, e[0], e[1]), (_p_warp, e[1], e[2]), (_p_head, e[2], e[3]), (_p_tail, e[3], e[4]))
        self._ready = [ctx.Event() for _ in stages]
        self._procs = [ctx.Process(target=fn, args=(self._cfg, a, b, r, os.getpid()), daemon=True,
                                   name=f"liveportrait-{fn.__name__[3:]}")
                       for (fn, a, b), r in zip(stages, self._ready)]
        for p in self._procs:
            p.start()
        e[0].attach(), e[4].attach()
        self._collector = threading.Thread(target=self._collect, name="liveportrait-collect", daemon=True)
        self._collector.start()

    def wait_ready(self, timeout: float = 180.0) -> None:
        deadline = time.time() + timeout
        for r in self._ready:
            while not r.wait(0.25):
                if not all(p.is_alive() for p in self._procs):
                    raise RuntimeError("a LivePortrait pipeline stage exited during start-up")
                if time.time() > deadline:
                    raise RuntimeError("LivePortrait pipeline did not become ready in time")

    @property
    def alive(self) -> bool:
        return not self._closed and all(p.is_alive() for p in self._procs)

    def submit(self, chip_u8: np.ndarray, delta: np.ndarray, tag) -> None:
        """Blocks while the first stage is busy (back-pressure). chip_u8: (256,256,3) uint8 RGB."""
        if not self.alive:
            raise RuntimeError("LivePortrait pipeline is not running")
        with self._lock:
            i = self._next_id
            self._next_id += 1
            self._tags[i] = tag
        x = (chip_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        self._edges[0].put(x, {"id": i, "delta": np.asarray(delta, np.float32)})

    def _collect(self):
        out_edge = self._edges[4]
        while not self._closed:
            try:
                meta = out_edge.q.get(timeout=0.5)
            except queue.Empty:
                if not self._closed and not all(p.is_alive() for p in self._procs):
                    self._closed = True
                    if self._on_failure:
                        self._on_failure(RuntimeError("a LivePortrait pipeline stage died"))
                    return
                continue
            if meta is None:
                return
            out = np.clip(out_edge.arr, 0, 255).astype(np.uint8)
            out_edge.empty.release()
            with self._lock:
                tag = self._tags.pop(meta["id"], None)
            try:
                self._on_result(tag, out, meta.get("pose"))
            except Exception:                        # a bad callback must not stop the collector
                pass

    def close(self) -> None:
        if self._closed and not any(p.is_alive() for p in self._procs):
            return
        self._closed = True
        try:
            self._edges[0].q.put_nowait(None)        # sentinel flows through every stage
        except Exception:
            pass
        for p in self._procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
        for e in self._edges:
            e.unlink()
