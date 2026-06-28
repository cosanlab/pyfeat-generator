#!/usr/bin/env python
"""Production compositor: DETAIL-COMPOSITE (pure-gen+).

The generator (D15) produces a strong, correct edited face for every expression (incl. diffuse ones like
surprise: raised brows, widened eyes) but it is (a) slightly soft and (b) tonally mismatched at the
face-oval boundary (seam). An earlier "edit-local" attempt localized the blend to high-change regions,
which fixed soft+seam but DROPPED diffuse cues (the brow raise vanished -> surprise looked weak, original
eyebrows showed through). So we keep the FULL generator face and fix only its two faults:
  1. color_match the generator to the source within the face -> kills the tonal seam + any color cast;
  2. add the SOURCE's high-frequency detail back on the skin -> restores crispness / face texture;
  3. composite with an eroded, feathered face mask -> the outer ring stays pure source -> no oval seam.

Tunables: detail (source high-freq weight), erode_px (boundary keep-out), k/s (boundary feather).
See scripts/m3_composite_{v2,decomp,ab}.py for the investigation (pure-gen / multiband / edit-local)."""
from __future__ import annotations
import torch
import torch.nn.functional as F
import kornia


def _blur(x, k, s):
    return kornia.filters.gaussian_blur2d(x, (k, k), (s, s))


def _erode(m, r):
    return 1 - F.max_pool2d(1 - m, 2 * r + 1, 1, r)


def color_match(gen, chip, mask):
    """Match gen's per-channel mean/std to chip within the face mask (tone/illumination alignment).
    gen, chip: (B,3,H,W); mask: (B,1,H,W). Vectorized over batch+channel (no python loop): masked
    per-(b,c) mean + unbiased std, same as the per-element form; mask-empty batches pass through."""
    m = (mask > 0.5).to(gen.dtype)                                  # (B,1,H,W)
    cnt = m.sum(dim=(2, 3), keepdim=True)                           # (B,1,1,1) masked pixel count
    safe = cnt.clamp(min=1.0)
    denom = (cnt - 1).clamp(min=1.0)                                # unbiased (ddof=1), matching tensor.std()

    def mean_std(x):
        mean = (x * m).sum((2, 3), keepdim=True) / safe            # (B,3,1,1)
        var = (((x - mean) ** 2) * m).sum((2, 3), keepdim=True) / denom
        return mean, var.sqrt()

    gm, gs = mean_std(gen); cm, cs = mean_std(chip)
    out = (gen - gm) / (gs + 1e-5) * (cs + 1e-5) + cm
    out = torch.where(cnt > 0.5, out, gen)                          # empty-mask batches unchanged
    return out.clamp(0, 1)


def detail_composite(base, warp, cov, mouth, chip, detail=0.9, erode_px=12, k=25, s=8.0, no_detail=None):
    """Pure-gen+ composite. All tensors (B,C,H,W); cov/mouth (B,1,H,W). Returns (B,3,H,W).

    base = the assembled edited face (generator on the lower face + WARPED SOURCE on the forehead/brow,
           see ExpressionRenderer.composite); warp = warped-source render on the EDITED mesh (for the
           high-frequency detail term); cov = face coverage; mouth = new mouth-interior mask;
           chip = original source image; no_detail = region to SKIP detail in (the warped-source upper
           face is already real texture, and adding more there can re-introduce a brow edge).

    Color-matches base to source, adds aligned high-frequency detail from the warped source on the skin,
    composites under an eroded+feathered face mask so the outer ring stays pure source (no oval seam).
    The detail comes from the WARPED source (not the original chip) so its texture is already at the
    edited position -> no ghost when features move."""
    basem = color_match(base, chip, cov)                             # tone-match -> kill seam / color cast
    hi = warp - _blur(warp, 5, 1.5)                                  # WARPED-source fine texture (aligned)
    skin = _erode(cov, 4) * (1 - F.max_pool2d(mouth, 9, 1, 4))       # skin only, not the new mouth opening
    if no_detail is not None:
        skin = skin * (1 - no_detail)                               # e.g. the warped-source upper face
    detailed = (basem + detail * hi * skin).clamp(0, 1)            # restore crispness at moved positions
    fm = _blur(_erode(cov, erode_px), k, s)                          # eroded boundary -> outer ring is source
    return (chip * (1 - fm) + detailed * fm).clamp(0, 1)
