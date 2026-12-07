# pyfeat-generator

Runtime for conditional facial-expression editing and face resynthesis — the
`FaceEditor` / `LiveEditSession` API used by [pyfeat-live](https://github.com/cosanlab/pyfeat-live),
built on [py-feat](https://github.com/cosanlab/py-feat) 2.0. Model weights are
fetched from the `py-feat` HuggingFace org (`py-feat/pyfeat-generator*`).

MIT licensed.

## Install

```bash
pip install pyfeat-generator
```

Pulls `py-feat >= 2.0.3` and `torch >= 2.12`. Model weights download from the
public `py-feat` HuggingFace org on first use (cached thereafter).

## Device support

`FaceEditor` / `LiveEditSession` run on **NVIDIA CUDA, Apple Silicon (MPS), and
CPU**. The rasterizer auto-selects a backend for the device; all three are
parity-gated to byte-identical output, so results never depend on the machine.

| Device | Backend | Notes |
|--------|---------|-------|
| NVIDIA CUDA | `nvdiffrast` | Fastest. **Optional** — `pip install nvdiffrast` separately (needs the CUDA toolkit). Falls back to `torch` if absent. |
| Apple Silicon (MPS) | `metal` | Fused `torch.mps.compile_shader` kernel. **Requires torch ≥ 2.12** (this package's floor); older torch falls back to `torch`. |
| CPU / other | `torch` | Pure-PyTorch, device-agnostic. Always works; slowest. |

`nvdiffrast` is **never imported off CUDA** (the auto-selector guards it behind
`torch.cuda.is_available()`), so it is not a dependency and is not needed on a
Mac. Force a backend with the env var `AU_RASTER_BACKEND=nvdiffrast|metal|torch`.

## LivePortrait renderer

`pyfeat_generator.liveportrait.LivePortraitSession` edits a face in a photo or a live video stream
from AU or ARKit-blendshape values, rendering with [LivePortrait](https://github.com/KwaiVGI/LivePortrait)
(MIT; its inference code is vendored in `liveportrait/_lp/`).

```python
from pyfeat_generator.liveportrait import LivePortraitSession

session = LivePortraitSession()                      # downloads the model files on first use
out = session.edit_image(rgb, aus={"AU12": 3.0}, strength=1.0)
```

Model files are downloaded from the Hugging Face Hub at pinned revisions on first use:

| What | Repository | Size |
|---|---|---|
| Weights | `KlingTeam/LivePortrait` | ~520 MB |
| Core ML models (Apple Silicon only) | `py-feat/pyfeat-generator-liveportrait-coreml` | ~320 MB |
| AU and blendshape maps | `py-feat/pyfeat-generator-liveportrait-maps` | < 1 MB |

`LIVEPORTRAIT_WEIGHTS`, `LIVEPORTRAIT_COREML`, `LIVEPORTRAIT_AU_MAP` and `LIVEPORTRAIT_BS_MAP`
point at local copies instead. On Apple Silicon the session runs a multi-process Core ML + MPS
pipeline (about 30 fps on an M5 Max with torch 2.15); elsewhere it runs serially in PyTorch on
CUDA or CPU. `tools/export_liveportrait_coreml.py` rebuilds the Core ML models.
