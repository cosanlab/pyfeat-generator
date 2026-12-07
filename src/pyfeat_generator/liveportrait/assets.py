"""Where the LivePortrait renderer's model files come from.

Nothing is bundled with the package. On first use the files are downloaded from the Hugging Face
Hub at pinned revisions (weights into the huggingface_hub cache, Core ML models into a plain
directory under HF_HOME):

  weights   KlingTeam/LivePortrait (MIT)                    ~520 MB   all platforms
  Core ML   py-feat/pyfeat-generator-liveportrait-coreml    ~320 MB   Apple Silicon only

`LIVEPORTRAIT_WEIGHTS` / `LIVEPORTRAIT_COREML` (or the session arguments) point at local
directories instead and skip the download.
"""
from __future__ import annotations

import os
import platform
import sys

WEIGHTS_REPO = "KlingTeam/LivePortrait"
WEIGHTS_REVISION = "82a4fa6735ca58432b6ce39301b4b9ee066dea47"
WEIGHT_FILES = ("base_models/appearance_feature_extractor.pth", "base_models/motion_extractor.pth",
                "base_models/spade_generator.pth", "base_models/warping_module.pth",
                "retargeting_models/stitching_retargeting_module.pth")

COREML_REPO = "py-feat/pyfeat-generator-liveportrait-coreml"
COREML_REVISION = "4b52aededdffabe2b5e315dfbbe525139f7dbade"


def weights_ok(path: str | None) -> bool:
    return bool(path) and all(os.path.isfile(os.path.join(path, f)) for f in WEIGHT_FILES)


def weights_dir() -> str:
    """Directory holding `base_models/` and `retargeting_models/`, downloading them if needed."""
    from huggingface_hub import snapshot_download
    snap = snapshot_download(WEIGHTS_REPO, revision=WEIGHTS_REVISION,
                             allow_patterns=["liveportrait/" + f for f in WEIGHT_FILES])
    return os.path.join(snap, "liveportrait")


def coreml_supported() -> bool:
    if not (sys.platform == "darwin" and platform.machine() == "arm64"):
        return False
    try:
        import coremltools  # noqa: F401
    except Exception:
        return False
    return True


def coreml_dir() -> str | None:
    """Directory holding the .mlpackage models, or None where Core ML cannot be used."""
    if not coreml_supported():
        return None
    from huggingface_hub import constants, snapshot_download
    # Not the shared hub cache: its snapshots are symlinks into a blob store, and Core ML's compiler
    # fails on a symlinked weight.bin. `local_dir` writes real files; the revision is in the path so
    # a new pin gets a fresh directory.
    target = os.path.join(constants.HF_HOME, "pyfeat-generator", "liveportrait-coreml-" + COREML_REVISION[:12])
    return snapshot_download(COREML_REPO, revision=COREML_REVISION, allow_patterns=["*.mlpackage/**"], local_dir=target)
