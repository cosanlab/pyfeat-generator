#!/usr/bin/env python
"""Shared high-frequency / texture utilities for D16 (loss + eval metric, kept consistent).

The waxy-texture artifact is a texture/lighting domain gap: studio skin carries 3-5x the high-frequency
skin energy the generator learned to produce (HF-ratio ~0.72 waxy on studio vs ~0.99 in-dist). These
helpers (1) give the training loop an HF-detail loss to close that gap and (2) give the eval harness the
HF-ratio metric to score it, both off the SAME high-pass so train and eval can't drift apart.

  highpass(x)             x - gaussian_lowpass(x)           the HF band
  hf_l1(out, tgt, mask)   L1 on the HF band over a mask     >> training loss (paired self-reenactment)
  gram_texture(out, tgt)  L1 of Gram(HF*mask) statistics    >> training loss (texture stats, unpaired-safe)
  hf_ratio(out, src, mask) std(HF_out)/std(HF_src)          >> eval metric (~1.0 ok, <<1.0 waxy, >1.0 over-sharp)
"""
from __future__ import annotations
import torch
import kornia


def highpass(x: torch.Tensor, ksize: int = 9, sigma: float = 2.0) -> torch.Tensor:
    """(B,3,H,W) in [0,1] -> high-pass band (same shape). Same kernel as m3_composite_decomp."""
    lo = kornia.filters.gaussian_blur2d(x, (ksize, ksize), (sigma, sigma))
    return x - lo


def _masked_mean(v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """v,(B,1,H,W); mask,(B,1,H,W) in [0,1]. Mask-weighted mean over all pixels/batch."""
    return (mask * v).sum() / (mask.sum() * v.shape[1] + 1e-6)


def hf_l1(out: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
          ksize: int = 9, sigma: float = 2.0) -> torch.Tensor:
    """L1 between the HF bands of out and target over `mask` (skin/coverage).

    out/target are a registered neutral->expressive self-reenactment pair, so they are roughly aligned;
    plain recon L1 is dominated by low-freq, so it under-weights exactly the detail that goes waxy. This
    term pushes the synthesized skin to carry the target's high-freq texture. Start small (can fight
    adv/l1 and inject noise); weight via the harness.
    """
    d = (highpass(out, ksize, sigma) - highpass(target, ksize, sigma)).abs().mean(1, keepdim=True)
    return _masked_mean(d, mask)


def _gram(feat: torch.Tensor) -> torch.Tensor:
    b, c, h, w = feat.shape
    f = feat.reshape(b, c, h * w)
    return f @ f.transpose(1, 2) / (c * h * w)


def gram_texture(out: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                 ksize: int = 9, sigma: float = 2.0) -> torch.Tensor:
    """Texture-statistics loss: L1 between Gram matrices of the masked HF band (alignment-free).

    Unlike hf_l1 this matches texture *statistics*, not pixel-aligned detail, so it is the safer term when
    out/target are not perfectly registered (and the candidate to reuse against unpaired studio stills).
    """
    mo = highpass(out, ksize, sigma) * mask
    mt = highpass(target, ksize, sigma) * mask
    return (_gram(mo) - _gram(mt)).abs().mean()


def focal_frequency(out: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Focal Frequency Loss (Jiang et al. 2021): weighted L2 between the 2D spectra of out and target,
    focally up-weighting the frequencies that are hardest to match. Unlike a pixel HF-L1 (which is mean-
    seeking and blurs on misaligned texture), this lives in the frequency domain, so it directly penalizes
    a MISSING high-freq band — the right pressure for texture. out/target are paired/aligned (B,3,H,W) [0,1];
    optional mask focuses on the face (zero outside before the transform)."""
    if mask is not None:
        out = out * mask; target = target * mask
    fo = torch.fft.rfft2(out.float(), norm="ortho")
    ft = torch.fft.rfft2(target.float(), norm="ortho")
    d2 = (fo - ft).abs() ** 2                                       # squared spectral distance per freq
    w = d2.detach()
    w = w / (w.amax(dim=(-2, -1), keepdim=True) + 1e-8)            # focal weight in [0,1]: hard freqs weigh more
    return (w * d2).mean()


@torch.no_grad()
def hf_ratio(out: torch.Tensor, src: torch.Tensor, mask: torch.Tensor,
             ksize: int = 9, sigma: float = 2.0, thresh: float = 0.5) -> float:
    """std(HF in synthesized region) / std(HF in same source region). The Phase-0 texture metric.

    ~1.0 = texture preserved; <<1.0 = waxy (generator smoothed it); >1.0 = over-sharpened. Reported per
    domain; consistency = high mean AND low cross-domain spread. (Matches the doc's 0.72/0.99 numbers:
    std ratio = sqrt of the variance ratio printed by m3_composite_decomp.)
    """
    m = mask > thresh
    if m.sum() == 0:
        return float("nan")
    eo = highpass(out, ksize, sigma).pow(2).mean(1, keepdim=True)[m]
    es = highpass(src, ksize, sigma).pow(2).mean(1, keepdim=True)[m]
    return float((eo.mean() / (es.mean() + 1e-9)).sqrt())
