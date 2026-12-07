"""Where the LivePortrait renderer's model files come from.

Nothing is bundled with the package. On first use the files are downloaded from the Hugging Face
Hub at pinned revisions (weights into the huggingface_hub cache, Core ML models into a plain
directory under HF_HOME):

  weights   KlingTeam/LivePortrait (MIT)                    ~520 MB   all platforms
  Core ML   py-feat/pyfeat-generator-liveportrait-coreml    ~320 MB   Apple Silicon only

`LIVEPORTRAIT_WEIGHTS` / `LIVEPORTRAIT_COREML` (or the session arguments) point at local
directories instead and skip the download.

`status()` says what is already on disk without touching the network; `download(progress)` fetches
the rest and reports bytes, so an application can ask before downloading and show progress.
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
COREML_PACKAGES = ("appearance_fp16", "motion_fp32", "spade_head_fp16", "spade_tail_u8_fp16", "spade_fp16")
_PACKAGE_FILES = ("Manifest.json", "Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin")


def weights_ok(path: str | None) -> bool:
    return bool(path) and all(os.path.isfile(os.path.join(path, f)) for f in WEIGHT_FILES)


def coreml_supported() -> bool:
    if not (sys.platform == "darwin" and platform.machine() == "arm64"):
        return False
    try:
        import coremltools  # noqa: F401
    except Exception:
        return False
    return True


def _coreml_target() -> str:
    # Not the shared hub cache: its snapshots are symlinks into a blob store, and Core ML's compiler
    # fails on a symlinked weight.bin. `local_dir` writes real files; the revision is in the path so
    # a new pin gets a fresh directory.
    from huggingface_hub import constants
    return os.path.join(constants.HF_HOME, "pyfeat-generator", "liveportrait-coreml-" + COREML_REVISION[:12])


def _coreml_files() -> list[str]:
    return [f"{p}.mlpackage/{f}" for p in COREML_PACKAGES for f in _PACKAGE_FILES]


def _cached_weights_dir() -> str | None:
    """The weights directory if every file is already in the hub cache (no network), else None."""
    from huggingface_hub import try_to_load_from_cache
    first = None
    for f in WEIGHT_FILES:
        hit = try_to_load_from_cache(WEIGHTS_REPO, "liveportrait/" + f, revision=WEIGHTS_REVISION)
        if not isinstance(hit, str):
            return None
        first = first or hit
    return os.path.dirname(os.path.dirname(first))           # .../liveportrait


def _coreml_present() -> bool:
    target = _coreml_target()
    return all(os.path.isfile(os.path.join(target, f)) for f in _coreml_files())


def _local_override(var: str) -> str | None:
    return os.environ.get(var) or None


def status() -> dict:
    """What is on disk, without touching the network: {'ready', 'weights', 'coreml'}. 'coreml' is
    None where Core ML is not used. Local overrides (LIVEPORTRAIT_WEIGHTS / _COREML) count as present."""
    weights = bool(_local_override("LIVEPORTRAIT_WEIGHTS")) or _cached_weights_dir() is not None
    coreml = None
    if coreml_supported():
        coreml = bool(_local_override("LIVEPORTRAIT_COREML")) or _coreml_present()
    return {"ready": weights and coreml is not False, "weights": weights, "coreml": coreml}


def _progress_tqdm(report):
    """A tqdm class for huggingface_hub that forwards byte increments to `report(n)` and prints nothing."""
    from huggingface_hub.utils import tqdm as hf_tqdm

    class _Bar(hf_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            if n:
                report(n)
            return super().update(n)

    return _Bar


def download(progress=None) -> None:
    """Fetch whatever `status()` reports missing. `progress(done_bytes, total_bytes)` is called as
    bytes arrive (from the downloading thread); totals cover only the files still to fetch."""
    from huggingface_hub import HfApi, hf_hub_download
    jobs = []                                                # (repo, revision, filename, local_dir)
    st = status()
    if not st["weights"]:
        jobs += [(WEIGHTS_REPO, WEIGHTS_REVISION, "liveportrait/" + f, None) for f in WEIGHT_FILES]
    if st["coreml"] is False:
        target = _coreml_target()
        jobs += [(COREML_REPO, COREML_REVISION, f, target) for f in _coreml_files()
                 if not os.path.isfile(os.path.join(target, f))]
    if not jobs:
        return
    sizes = {}
    for repo, rev in {(j[0], j[1]) for j in jobs}:
        for sib in HfApi().model_info(repo, revision=rev, files_metadata=True).siblings:
            sizes[(repo, sib.rfilename)] = sib.size or 0
    total = sum(sizes.get((j[0], j[2]), 0) for j in jobs)
    done = [0]

    def report(n):
        done[0] += n
        if progress:
            progress(min(done[0], total), total)

    if progress:
        progress(0, total)
    bar = _progress_tqdm(report)
    for repo, rev, filename, local_dir in jobs:
        before = done[0]
        hf_hub_download(repo, filename, revision=rev, local_dir=local_dir, tqdm_class=bar)
        short = sizes.get((repo, filename), 0) - (done[0] - before)
        if short > 0:                                        # already cached, or no byte-level reporting
            report(short)


def weights_dir() -> str:
    """Directory holding `base_models/` and `retargeting_models/`, downloading them if needed."""
    path = _cached_weights_dir()
    if path is None:
        download()
        path = _cached_weights_dir()
    if path is None:
        raise RuntimeError(f"LivePortrait weights are incomplete after download from {WEIGHTS_REPO}")
    return path


def coreml_dir() -> str | None:
    """Directory holding the .mlpackage models, or None where Core ML cannot be used."""
    if not coreml_supported():
        return None
    if not _coreml_present():
        download()
    return _coreml_target()
