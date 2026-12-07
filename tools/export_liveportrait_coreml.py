"""Convert LivePortrait's 2D networks to Core ML for `pyfeat_generator.liveportrait` on Apple Silicon.

Writes five .mlpackage directories:

  appearance_fp16      image (1,3,256,256)            -> 3D appearance feature     pipelined mode
  motion_fp32          image (1,3,256,256)            -> pose/expression vector    both modes
  spade_head_fp16      feature (1,256,64,64)          -> decoder trunk (1,512,64,64)  pipelined mode
  spade_tail_u8_fp16   h (1,512,64,64) + feature      -> image (512,512,3), 0..255    pipelined mode
  spade_fp16           feature (1,256,64,64)          -> image (1,3,512,512), 0..1    serial mode

The warping module is not converted: it stays in PyTorch on MPS (see liveportrait/mps_opt.py).

Choices that were measured, not guessed (M5 Max, coremltools 9.0):
  * The motion extractor stays fp32. In fp16 its pose/expression heads lose enough precision to
    make the rendered face jitter.
  * Deployment target is macOS 15. Newer targets produced a much slower decoder.
  * The decoder is split in two (head, tail) so the pipelined renderer can run the halves in
    separate processes on different compute units. The tail emits HWC uint8-range pixels so the
    caller does no per-pixel work in Python.

Requirements: macOS, coremltools 9.0, numpy < 2.4 (conversion fails with newer numpy; prediction
does not care), torch, plus LivePortrait's own imports (opencv-python, pyyaml, rich).

  python tools/export_liveportrait_coreml.py \
      --repo ~/src/LivePortrait --weights ~/weights/liveportrait --out ~/coreml

`--weights` is the directory holding `base_models/` and `retargeting_models/` from the
Hugging Face repo KlingTeam/LivePortrait. Add `--compare DIR` to check the new models against a
previously exported set.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MOTION_KEYS = ("pitch", "yaw", "roll", "t", "exp", "scale", "kp")   # order the session unpacks


def load_wrapper(repo: str, weights: str):
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_wrapper import LivePortraitWrapper

    def ckpt(rel):
        return os.path.join(weights, rel)

    wrapper = LivePortraitWrapper(InferenceConfig(
        checkpoint_F=ckpt("base_models/appearance_feature_extractor.pth"),
        checkpoint_M=ckpt("base_models/motion_extractor.pth"),
        checkpoint_G=ckpt("base_models/spade_generator.pth"),
        checkpoint_W=ckpt("base_models/warping_module.pth"),
        checkpoint_S=ckpt("retargeting_models/stitching_retargeting_module.pth"),
        flag_force_cpu=True, flag_use_half_precision=False))
    # Spectral norm is a training-time reparametrisation; baking it in gives plain convs to trace.
    for m in wrapper.spade_generator.modules():
        try:
            nn.utils.remove_spectral_norm(m)
        except ValueError:
            pass
    for net in (wrapper.spade_generator, wrapper.motion_extractor, wrapper.appearance_feature_extractor):
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
    return wrapper


def example_image(repo: str, path: str | None) -> torch.Tensor:
    """A real face as the trace/verification input: (1, 3, 256, 256) float32 in 0..1."""
    import cv2
    path = path or os.path.join(repo, "assets", "examples", "source", "s9.jpg")
    bgr = cv2.imread(path)
    if bgr is None:
        raise SystemExit(f"cannot read example image {path}; pass --image")
    h, w = bgr.shape[:2]
    s = min(h, w)
    bgr = bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.from_numpy((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy())


def build_modules(w):
    sp = w.spade_generator

    class Motion(nn.Module):
        def forward(self, image):
            d = w.motion_extractor(image)
            return torch.cat([d[k].reshape(1, -1) for k in MOTION_KEYS], dim=1)

    class Appearance(nn.Module):
        def forward(self, image):
            return w.appearance_feature_extractor(image)

    class SpadeFull(nn.Module):
        def forward(self, feature):
            return sp(feature=feature)

    class SpadeHead(nn.Module):
        def forward(self, feature):
            h = sp.fc(feature)
            for i in range(6):
                h = getattr(sp, f"G_middle_{i}")(h, feature)
            return h

    class SpadeTailU8(nn.Module):
        def forward(self, h, feature):
            h = sp.up_0(sp.up(h), feature)
            h = sp.up_1(sp.up(h), feature)
            img = torch.sigmoid(sp.conv_img(F.leaky_relu(h, 2e-1)))
            return img[0].permute(1, 2, 0) * 255.0

    return Motion(), Appearance(), SpadeFull(), SpadeHead(), SpadeTailU8()


def convert(module, example, names, path, precision):
    import coremltools as ct
    with torch.no_grad():
        traced = torch.jit.trace(module.eval(), example, check_trace=False)
    model = ct.convert(
        traced,
        inputs=[ct.TensorType(name=n, shape=e.shape, dtype=np.float32) for n, e in zip(names, example)],
        outputs=[ct.TensorType(name="out", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT32 if precision == "fp32" else ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        convert_to="mlprogram")
    model.save(path)


def predict(path, feed):
    import coremltools as ct
    m = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_GPU)
    return next(iter(m.predict(feed).values())).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, help="checkout of https://github.com/KwaiVGI/LivePortrait")
    ap.add_argument("--weights", required=True, help="dir with base_models/ and retargeting_models/")
    ap.add_argument("--out", required=True, help="output dir for the .mlpackage directories")
    ap.add_argument("--image", help="face image used to trace and verify (default: a LivePortrait example)")
    ap.add_argument("--compare", help="dir of previously exported models to diff the new ones against")
    args = ap.parse_args()
    repo, weights, out = (os.path.abspath(os.path.expanduser(p)) for p in (args.repo, args.weights, args.out))
    os.makedirs(out, exist_ok=True)

    w = load_wrapper(repo, weights)
    motion, appearance, spade_full, spade_head, spade_tail = build_modules(w)
    x = example_image(repo, args.image)
    with torch.no_grad():
        feat3d = w.appearance_feature_extractor(x)
        kp = w.transform_keypoint(w.get_kp_info(x))
        # a small non-zero motion so the warped feature is a realistic decoder input
        warped = w.warping_module(feat3d, kp_source=kp, kp_driving=kp + 0.003)["out"]
        trunk = spade_head(warped)

    #        name                  module       example inputs    input names         precision
    jobs = [("appearance_fp16",    appearance,  (x,),             ["image"],          "fp16"),
            ("motion_fp32",        motion,      (x,),             ["image"],          "fp32"),
            ("spade_head_fp16",    spade_head,  (warped,),        ["feature"],        "fp16"),
            ("spade_tail_u8_fp16", spade_tail,  (trunk, warped),  ["h", "feature"],   "fp16"),
            ("spade_fp16",         spade_full,  (warped,),        ["feature"],        "fp16")]

    worst_ok = True
    for name, module, example, names, precision in jobs:
        path = os.path.join(out, name + ".mlpackage")
        convert(module, example, names, path, precision)
        feed = {n: e.numpy() for n, e in zip(names, example)}
        with torch.no_grad():
            ref = module(*example).numpy()
        got = predict(path, feed)
        scale = float(np.abs(ref).max()) or 1.0
        err = float(np.abs(got - ref).max())
        line = f"{name:20s} out {tuple(got.shape)}  max|coreml - torch| = {err:.4g} ({100 * err / scale:.2f}% of range)"
        if args.compare:
            old = os.path.join(os.path.abspath(os.path.expanduser(args.compare)), name + ".mlpackage")
            if os.path.isdir(old):
                line += f"  max|new - previous| = {float(np.abs(got - predict(old, feed)).max()):.4g}"
            else:
                line += "  (no previous model)"
        print(line)
        worst_ok &= err / scale < 0.05
    if not worst_ok:
        raise SystemExit("a converted model differs from PyTorch by more than 5% of its output range")
    print(f"wrote {len(jobs)} models to {out}")


if __name__ == "__main__":
    main()
