#!/usr/bin/env python
"""ExpressionRenderer — the consolidated one-shot expression-editing product path.

Wires the validated pieces into one usable class:
  source image (chip + py-feat mesh/pose/AUs) → PLS co-activated geometry edit → warp source texture onto the
  edited mesh (nvdiffrast) → appearance generator (mask-gated residual) → edited image.

Geometry edit = Editor.load_pls_head (the entangled PLS — co-activated, real-shaped expression geometry, the
validated editor). Appearance = the D-series generator (D12 diverse-data default (best); D8 CelebV-HQ-only; D3 smile specialist).
Trustworthy landing on held-out OF3 (77 neutral sources, mean±SEM): smile +0.137±0.034, disgust +0.137±0.039
(both land); surprise +0.064±0.045 (marginal); single-AU / brow-furrow do NOT land. id-cos(gen,src) ~0.4.

    source scripts/nvdiffrast_env.sh && /Storage/Projects/au_deep/code/.venv/bin/python scripts/m3_expression_renderer.py
"""
from __future__ import annotations

import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from pyfeat_generator.render._m3.m3_neural_render import render_buffers, TESS, V
from pyfeat_generator.render._m3.m3_edit_sharp import render_textured
from pyfeat_generator.render._m3.m3_d1_appear import UNetA, UNetA2
from pyfeat_generator.render._m3.m3_gen_cnx import GenCNX
from pyfeat_generator.render._m3.m3_au_direct import umeyama
from pyfeat_generator.render._m3.m3_inpaint import interior_masks
from pyfeat_generator.render._m3.m3_composite import detail_composite, _blur, _erode
from pyfeat_generator.render._m3.m3_uv_probe import canonical_uv
from pyfeat_generator.render._m3.m3_uv_tex import bake_uv, sample_uv
from pyfeat_generator.render._m3.m3_mouth_interior import mouth_interior
from pyfeat_generator.render._m3.m3_mouth_pbr import mouth_interior_pbr
from pyfeat_generator.render._m3.m3_mouth_transfer import transfer_teeth
from pyfeat_generator.render._m3.m3_inpaint_v5 import InpaintCNX
from pyfeat_generator.editor import Editor
from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster on MPS/CPU

MODELS = "/Storage/Projects/pyfeat_generator/models"


def _umeyama_batch(X, Y):
    """Batched umeyama (vectorized over sources). X (V,3) reference, Y (B,V,3) targets.
    Returns s (B,), R (B,3,3) s.t. Y_b ~ s_b*(X@R_b.T)+t — apply to a canonical delta as
    s_b*(delta @ R_b.T). Matches m3_au_direct.umeyama per source."""
    Vn = X.shape[0]
    mx = X.mean(0); my = Y.mean(1)                          # (3,), (B,3)
    Xc = X - mx; Yc = Y - my[:, None]                       # (V,3), (B,V,3)
    S = np.einsum("bvj,vk->bjk", Yc, Xc) / Vn               # (B,3,3)  == per-source Yc.T@Xc / V
    U, D, Vt = np.linalg.svd(S)
    d = np.sign(np.linalg.det(U @ Vt))                      # (B,)
    Dm = np.broadcast_to(np.eye(3, dtype=S.dtype), S.shape).copy(); Dm[:, 2, 2] = d
    R = U @ Dm @ Vt                                         # (B,3,3)
    s = (D * np.stack([np.ones_like(d), np.ones_like(d), d], 1)).sum(1) / (Xc ** 2).sum() * Vn
    return s, R


class ExpressionRenderer:
    # validated co-activated presets (held-out OF3): smile/disgust LAND (~+0.14), surprise MARGINAL.
    EXPRESSIONS = {
        "smile":    [("AU06", 2.5), ("AU12", 3.0), ("AU25", 2.0)],
        "disgust":  [("AU04", 2.0), ("AU09", 3.0), ("AU10", 2.5)],
        "surprise": [("AU01", 2.5), ("AU02", 2.5), ("AU26", 2.5)],   # marginal — use with caution
    }

    def __init__(self, generator=f"{MODELS}/d15_appear.pt", pls=f"{MODELS}/pls_torch.pt",   # D15 = GenCNX face-backbone, best OOD (smile +0.249 vs D14 +0.102)
                 rig=f"{MODELS}/owned_rig.npz", device="cuda"):
        self.dev = device
        self.models_dir = os.path.dirname(generator) or MODELS     # sibling inpaint weights load from here (Mac override)
        self.ed = Editor(rig).load_pls_head(pls)                    # geometry editor (numpy PLS marginal)
        self.neutral = self.ed.neutral.astype(np.float32)
        sd = torch.load(generator, map_location=device)["state_dict"]
        is_gencnx2 = any(k.startswith("n1.") or k.startswith("up1.") for k in sd)  # GenCNX2 (noise-inject + pixelshuffle decoder)
        is_gencnx = any(k.startswith("enc.") for k in sd)          # GenCNX/GenCNX2 (ConvNeXt-V2 encoder) vs UNetA/UNetA2
        self.uneta2 = is_gencnx or sd.get("e1.0.weight", torch.zeros(1, 7)).shape[1] == 11   # both feed 11-ch buffers
        if is_gencnx2:
            from pyfeat_generator.render._m3.m3_gen_cnx2 import GenCNX2
            self.G = GenCNX2(in_ch=11, face_init=False).to(device).eval()
        else:
            self.G = (GenCNX(in_ch=11, face_init=False) if is_gencnx else UNetA2(in_ch=11) if self.uneta2 else UNetA(in_ch=7)).to(device).eval()
        self.G.load_state_dict(sd)
        self.tri = torch.tensor(np.array(json.load(open(TESS))["triangles"]), dtype=torch.int32, device=device)
        self.glctx = dr.RasterizeCudaContext()
        self.uv = canonical_uv(self.tri)                 # canonical 468-vert UV for the UV-bake HF source
        self._inpaint = {}                               # lazy-loaded mouth inpainters by filename

    def _aus(self, expression, aus, strength):
        if aus is not None: return {n: v * strength for n, v in aus.items()}
        if expression not in self.EXPRESSIONS:
            raise ValueError(f"unknown expression {expression!r}; choose {list(self.EXPRESSIONS)} or pass aus=")
        return {n: v * strength for n, v in self.EXPRESSIONS[expression]}

    def _edit_meshes(self, meshes, source_aus, aus_dict, pose, blendshapes=None):
        """Batched PLS edit + per-source umeyama re-frame -> edited meshes (np, B,V,3).
        Vectorized replacement for the per-source python loop (one batched PLS forward + one
        batched SVD instead of B of each) — helps batch throughput and the MPS/CPU path.
        blendshapes: optional {ARKit name: value} (already strength-scaled); when given, the
        canonical delta is the rig blendshape basis (bs @ B) instead of the AU PLS marginal —
        same identity-preserving umeyama, so it works in Live/Image just like AUs."""
        if blendshapes:
            ed = self.ed
            bs = np.zeros(len(ed.bs_names), np.float32)
            for n, v in blendshapes.items():
                j = ed.bs_idx.get(n)
                if j is not None:
                    bs[j] = v
            delta = np.repeat((bs @ ed.B).reshape(478, 3)[None], len(meshes), 0)   # (B,478,3) canonical
        else:
            delta = self.ed._pls_marginal_batch(source_aus, aus_dict, pose)        # (B,478,3) canonical delta
        s, R = _umeyama_batch(self.neutral, meshes[:, :478])                   # canonical -> each source frame
        edited = meshes.copy()
        edited[:, :478] = meshes[:, :478] + s[:, None, None] * (delta @ R.transpose(0, 2, 1))
        return edited

    @torch.no_grad()
    def render(self, chips, meshes, source_aus, pose=None, expression="smile", aus=None, strength=1.0):
        """Batched. chips (B,3,256,256) float[0,1]; meshes (B,478,3); source_aus (B,20); pose (B,3) or None.
        expression: a preset name, OR pass aus={'AU..': val}. Returns edited chips (B,3,256,256) float[0,1]."""
        chips = torch.as_tensor(chips, dtype=torch.float32, device=self.dev)
        meshes = np.asarray(meshes, np.float32); source_aus = np.asarray(source_aus, np.float32)
        pose = None if pose is None else np.asarray(pose, np.float32)
        aus_dict = self._aus(expression, aus, strength)
        edited = meshes.copy()
        for i in range(len(meshes)):
            delta = self.ed._pls_marginal(source_aus[i], aus_dict, None if pose is None else pose[i])   # canonical
            s_o, R_o = umeyama(self.neutral, meshes[i, :478])
            edited[i, :478] = meshes[i, :478] + s_o * (delta @ R_o.T)
        mt = torch.as_tensor(meshes, device=self.dev); et = torch.as_tensor(edited, device=self.dev)
        ren, cov, nrm, dis = render_buffers(self.glctx, chips, mt, et, self.tri)
        gin = torch.cat([ren, chips, cov, nrm, dis], 1) if self.uneta2 else torch.cat([ren, chips, cov], 1)
        rgb, alpha = self.G(gin); alpha = alpha * cov
        return (alpha * rgb + (1 - alpha) * ren).clamp(0, 1)

    def _rast_mesh(self, et, H=256, zscale=4.0):
        """Rasterize the edited mesh ONCE; the (rast, pos) is shared by every downstream
        interpolate (render_buffers / motion / upper-face / textured warp) so composite()
        rasterizes the full mesh once per frame instead of ~4x. Helps every backend."""
        vb = et[:, :V]
        x = vb[..., 0] * 2 - 1; y = 1 - vb[..., 1] * 2; z = vb[..., 2] * zscale
        pos = torch.stack([x, y, z, torch.ones_like(x)], -1).contiguous()
        rast, _ = dr.rasterize(self.glctx, pos, self.tri, (H, H))
        return rast, pos

    def composite(self, chips, meshes, source_aus, pose=None, expression="smile", aus=None, strength=1.0,
                  return_mask=False, return_stages=False, **kw):
        """Demo-ready DETAIL-COMPOSITE (pure-gen+): the full generator face (all expressions land,
        incl. surprise brows), color-matched to the source, with source high-frequency detail added back
        for crispness, under an eroded+feathered face mask so the oval boundary stays pure source (no
        seam). Same args as render(); returns (B,3,256,256) float[0,1]. With return_mask=True also returns
        a feathered face-coverage mask (B,1,256,256) for pasting the edited face back into a full frame.
        kw passes through to m3_composite.detail_composite (detail/erode_px/k/s)."""
        chips = torch.as_tensor(chips, dtype=torch.float32, device=self.dev)
        meshes = np.asarray(meshes, np.float32); source_aus = np.asarray(source_aus, np.float32)
        pose = None if pose is None else np.asarray(pose, np.float32)
        aus_dict = self._aus(expression, aus, strength)
        edited = self._edit_meshes(meshes, source_aus, aus_dict, pose)
        mt = torch.as_tensor(meshes, device=self.dev); et = torch.as_tensor(edited, device=self.dev)
        rast, pos = self._rast_mesh(et)                  # ONE full-mesh rasterization, shared by all interpolates below
        mouth = interior_masks(self.glctx, et)           # ONE mouth-interior rasterization, reused as disocc + composite mask
        ren, cov, nrm, dis = render_buffers(self.glctx, chips, mt, et, self.tri, rast=rast, pos=pos, disocc=mouth)
        gin = torch.cat([ren, chips, cov, nrm, dis], 1) if self.uneta2 else torch.cat([ren, chips, cov], 1)
        rgb, alpha = self.G(gin); alpha = alpha * cov
        # The warped source (ren) washes out MOVED features (esp. brows), and the generator's learned
        # alpha sits in a fixed band that doesn't track the motion -> moving brows fade. Boost alpha by a
        # geometric motion mask so the generator's rgb (which renders moved brows/folds correctly) is used
        # where the mesh moved; static skin keeps low alpha -> crisp warped source. (See _motion_mask.)
        alpha = torch.maximum(alpha, self._motion_mask(mt, et, rast=rast) * cov)
        gen = (alpha * rgb + (1 - alpha) * ren)
        rt = torch.stack([render_textured(self.glctx, et[i, :V], mt[i, :V, :2], self.tri, chips[i],
                                          rast=rast[i:i + 1], pos=pos[i:i + 1])[0]
                          for i in range(len(chips))])
        # FOREHEAD + BROW = the GENERATOR's raw rgb (not the warped source). A brow moves only ~5px, less
        # than its height, so WARPING it smears the top of the original brow into a 'half eyebrow' ghost
        # (and CodeFormer then sharpens it). The generator instead FULLY SYNTHESIZES the brow at its edited
        # position -> furrows for disgust, raises for surprise, with nothing left at the original position.
        # Pure rgb (not alpha*rgb+(1-alpha)*ren) so no warped-source ghost leaks in; no detail here either.
        m_up = self._upper_face_mask(et, rast=rast)
        base = m_up * rgb + (1 - m_up) * gen
        out = detail_composite(base, rt, cov, mouth, chips, no_detail=m_up, **kw)
        if return_stages:                          # diagnostic: every intermediate buffer, in display space
            stages = {
                "warp(ren)": ren, "gen_rgb": rgb, "alpha": alpha.expand(-1, 3, -1, -1),
                "gen": gen, "warp_detail(rt)": rt, "upper_mask": m_up.expand(-1, 3, -1, -1),
                "base": base, "composite": out,
            }
            return out, {k: v.detach().float().clamp(0, 1).cpu() for k, v in stages.items()}
        if return_mask:
            return out, _blur(cov, 11, 4.0)        # feathered face coverage, for full-frame paste-back
        return out

    def _get_inpaint(self, name="inpaint_v5.pt"):
        """Lazy-load a ConvNeXt-V2 mouth inpainter (teeth fill where the mouth opens). name = inpaint_v5/v6.pt."""
        if name not in self._inpaint:
            g = InpaintCNX("convnextv2_tiny", self.dev).to(self.dev).eval()
            sd = torch.load(f"{self.models_dir}/{name}", map_location=self.dev); sd = sd.get("state_dict", sd)
            g.load_state_dict(sd); self._inpaint[name] = g
        return self._inpaint[name]

    def composite_freq(self, chips, meshes, source_aus, pose=None, expression="smile", aus=None, strength=1.0,
                       sigma=2.0, ksz=9, gain=1.3, erode_px=12, hf_source="warp", uv_res=512, mouth_mode="pbr",
                       teeth_ref=None, mouth_tight=False, blendshapes=None, return_mask=False, return_stages=False):
        """Phase-1 FREQUENCY-DECOMPOSED composite (photorealistic texture, in-scene):
            out_skin = lowpass(generator edit) + highpass(real warped-source texture @ edited geometry).
        The HF band is wired from the REAL source (single-resample warp), so it STRUCTURALLY cannot smooth
        (no CNN owns high frequency); the generator owns only the low band (expression shading). Bonus: the
        brow-ghost is a LOW-frequency smear, so the high-pass discards it -> forehead/brow skin can take
        detail without the ghost that detail_composite's no_detail=m_up was avoiding. Feathered into the
        source so the boundary stays in-scene. Same args as composite()."""
        chips = torch.as_tensor(chips, dtype=torch.float32, device=self.dev)
        meshes = np.asarray(meshes, np.float32); source_aus = np.asarray(source_aus, np.float32)
        pose = None if pose is None else np.asarray(pose, np.float32)
        aus_dict = None if blendshapes else self._aus(expression, aus, strength)
        edited = self._edit_meshes(meshes, source_aus, aus_dict, pose,
                                   blendshapes={n: v * strength for n, v in blendshapes.items()} if blendshapes else None)
        mt = torch.as_tensor(meshes, device=self.dev); et = torch.as_tensor(edited, device=self.dev)
        rast, pos = self._rast_mesh(et); mouth = interior_masks(self.glctx, et)
        ren, cov, nrm, dis = render_buffers(self.glctx, chips, mt, et, self.tri, rast=rast, pos=pos, disocc=mouth)
        gin = torch.cat([ren, chips, cov, nrm, dis], 1) if self.uneta2 else torch.cat([ren, chips, cov], 1)
        rgb, alpha = self.G(gin); alpha = alpha * cov
        alpha = torch.maximum(alpha, self._motion_mask(mt, et, rast=rast) * cov)
        gen = alpha * rgb + (1 - alpha) * ren
        m_up = self._upper_face_mask(et, rast=rast)
        base = m_up * rgb + (1 - m_up) * gen                          # generator: shaded edit + clean forehead/brow
        if hf_source == "uv":                                         # sharper: bake source->UV@uv_res, sample @ edited geom
            tex, _ = bake_uv(self.glctx, chips, mt[:, :468, :2], self.uv, self.tri, R=uv_res)
            rt, _ = sample_uv(self.glctx, et[:, :468, :2], self.uv, tex, self.tri, H=chips.shape[-1])
        else:                                                         # single-resample screen-space warp (softer)
            rt = torch.stack([render_textured(self.glctx, et[i, :V], mt[i, :V, :2], self.tri, chips[i],
                                              rast=rast[i:i + 1], pos=pos[i:i + 1])[0] for i in range(len(chips))])
        base_low = _blur(base, ksz, sigma)
        rt_high = gain * (rt - _blur(rt, ksz, sigma))                  # the frequency split; gain restores HF amplitude lost to resampling
        skin = _erode(cov, 4) * (1 - F.max_pool2d(mouth, 9, 1, 4))     # all face skin incl forehead, minus mouth interior
        detailed = (skin * (base_low + rt_high) + (1 - skin) * base).clamp(0, 1)
        real_ok = mouth_mode == "real" and teeth_ref is not None
        if real_ok:                                                   # transplant the person's OWN captured real teeth
            sc, sm = teeth_ref                                        # (3,H,W) chip + (>=478,3) mesh of an open-mouth frame
            tt = [transfer_teeth(self.glctx, sc, sm, et[i]) for i in range(len(chips))]
            icol = torch.stack([t[0] for t in tt]); imask = _blur(torch.stack([t[1] for t in tt]), 7, 2.0)
            detailed = (imask * icol + (1 - imask) * detailed).clamp(0, 1)
        elif mouth_mode in ("inpaint", "inpaint_v6"):                 # learned inpaint: mask the opening, fill teeth
            name = "inpaint_v6.pt" if mouth_mode == "inpaint_v6" else "inpaint_v5.pt"
            if mouth_tight:                                           # live: fill the OPENING only (no outward dilation);
                mk = interior_masks(self.glctx, et, dilate=0)        # binary tight mask -> the inpaint net fills cleanly,
                mkc = _blur(_erode(mk, 1), 9, 3.0)                    # feathered+eroded composite edge -> no hard lip bleed
            else:
                mk = F.max_pool2d(mouth, 5, 1, 2); mkc = mk           # legacy: +6px dilated, hard edge (still path)
            fillc = (detailed * (1 - mk)).sum((2, 3), keepdim=True) / ((1 - mk).sum((2, 3), keepdim=True) + 1)
            with torch.no_grad():
                filled = self._get_inpaint(name)(torch.cat([detailed * (1 - mk) + fillc * mk, mk], 1))
            detailed = (detailed * (1 - mkc) + filled * mkc).clamp(0, 1)
        elif mouth_mode in ("proc", "pbr") or mouth_mode == "real":   # geometry teeth fan (pbr); also the "real" fallback
            lum = (0.299 * chips[:, 0] + 0.587 * chips[:, 1] + 0.114 * chips[:, 2])   # face luminance for lighting-match
            lum = (lum * cov[:, 0]).sum((1, 2)) / (cov[:, 0].sum((1, 2)) + 1)
            proc = mouth_mode == "proc"
            fn = mouth_interior if proc else mouth_interior_pbr
            mi = [fn(self.glctx, et[i]) if proc else fn(self.glctx, et[i], face_lum=lum[i]) for i in range(len(chips))]
            icol = torch.stack([m[0] for m in mi]); imask = _blur(torch.stack([m[1] for m in mi])[:, None], 7, 2.0)
            detailed = (imask * icol + (1 - imask) * detailed).clamp(0, 1)
        fm = _blur(_erode(cov, erode_px), 25, 8.0)                     # feather -> in-scene boundary = source
        out = (chips * (1 - fm) + detailed * fm).clamp(0, 1)
        if return_stages:
            return out, {k: v.detach().float().clamp(0, 1).cpu() for k, v in {
                "base": base, "base_low": base_low, "rt": rt, "rt_high": (rt_high + 0.5),
                "skin": skin.expand(-1, 3, -1, -1), "detailed": detailed, "composite_freq": out}.items()}
        if return_mask:
            return out, _blur(cov, 11, 4.0)
        return out

    _EYE_TOP = [159, 386, 158, 385, 160, 387]                        # upper-eyelid landmarks (above-eyes cutoff)

    def _upper_face_mask(self, et, margin=0.012, rast=None):
        """Soft mask of the forehead+brow region (everything above the eye line), via per-pixel mesh-y.
        Drives that region from the warped source so a moving brow leaves no ghost of its original
        position — robust to brow thickness/tail (unlike a landmark band, which missed the outer tail).
        Pass a precomputed `rast` (from _rast_mesh) to skip re-rasterizing the edited mesh."""
        vb = et[:, :V]
        if rast is None:
            x = vb[..., 0] * 2 - 1; y = 1 - vb[..., 1] * 2; z = vb[..., 2] * 4.0
            pos = torch.stack([x, y, z, torch.ones_like(x)], -1).contiguous()
            rast, _ = dr.rasterize(self.glctx, pos, self.tri, (256, 256))
        ypix, _ = dr.interpolate(vb[..., 1:2].contiguous(), rast, self.tri)   # per-pixel mesh-y (0 top..1 bot)
        ypix = ypix.flip(1).permute(0, 3, 1, 2)
        cut = float(et[0, self._EYE_TOP, 1].mean()) - margin                  # forehead+brow = y < cut
        m = torch.sigmoid((cut - ypix) / (margin * 0.6))
        covm = (rast[..., 3] > 0).float().flip(1)[:, None]
        return _blur(m, 21, 8.0) * covm

    def _motion_mask(self, mt, et, thresh_px=3.0, dilate_px=14, rast=None):
        """Per-pixel source->edited geometric displacement (px), normalized so >thresh_px -> 1, then
        DILATED + blurred. Marks where the face moved (brows / folds / jaw) so composite() can make alpha
        track the motion. The dilation matters: brow displacement is small (~5px), so a tight mask leaves
        a partial-alpha rim where gen blends rgb (moved brow) with the washed warp (old brow) -> faint
        double-brow / erased inner brow. Expanding it so alpha is a clean 1 over the whole brow + margin
        puts the soft transition out in plain skin instead.
        Pass a precomputed `rast` (from _rast_mesh) to skip re-rasterizing the edited mesh."""
        vb = et[:, :V]
        if rast is None:
            x = vb[..., 0] * 2 - 1; y = 1 - vb[..., 1] * 2; z = vb[..., 2] * 4.0
            pos = torch.stack([x, y, z, torch.ones_like(x)], -1).contiguous()
            rast, _ = dr.rasterize(self.glctx, pos, self.tri, (256, 256))
        disp = (et[:, :V, :2] - mt[:, :V, :2]).norm(dim=-1, keepdim=True).contiguous()
        m, _ = dr.interpolate(disp, rast, self.tri)
        m = m.flip(1).permute(0, 3, 1, 2) * 256.0                     # mesh units -> pixels
        mm = (m / thresh_px).clamp(0, 1)
        mm = F.max_pool2d(mm, 2 * dilate_px + 1, 1, dilate_px)        # expand to fully cover the brow + margin
        return _blur(mm, 21, 7.0)


def _selftest():
    import glob
    from PIL import Image
    from pyfeat_generator.render._m3.m3_neural_render import OUR, CHIP
    R = ExpressionRenderer()
    rng = np.random.default_rng(0); ch, me, au, po = [], [], [], []
    for c in sorted(glob.glob(OUR + "/chunk_*"))[60:70]:
        nm = c.split("/")[-1]
        m = np.load(c + "/v2_mesh478.npy"); a = np.load(c + "/au.npy"); p = np.load(c + "/pose.npy")[:, :3]
        ok = np.isfinite(m).all((1, 2)) & np.isfinite(a).all(1) & np.isfinite(p).all(1) & (a.max(1) < 0.30)
        r = np.where(ok)[0][:2]
        if len(r):
            ch.append(np.load(f"{CHIP}/{nm}/chips.npy")[r]); me.append(m[r]); au.append(a[r]); po.append(p[r])
    ch = np.concatenate(ch)[:6] / 255.0; me = np.concatenate(me)[:6]; au = np.concatenate(au)[:6]; po = np.concatenate(po)[:6]
    print(f"  [selftest] {len(ch)} sources")
    chips = torch.tensor(ch, dtype=torch.float32, device="cuda")
    cols = [chips]
    for ex in ["smile", "disgust", "surprise"]:
        cols.append(R.render(chips, me, au, po, expression=ex))
    grid = torch.cat([torch.cat([c[k] for c in cols], 2) for k in range(len(ch))], 1).cpu().numpy()
    out = "/scratch/ljchang/pyfeat_generator/expression_renderer_selftest.png"
    Image.fromarray((grid.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)).save(out)
    print(f"  ExpressionRenderer OK — rendered {len(ch)} sources × [source, smile, disgust, surprise]")
    print(f"  [saved] {out}")


if __name__ == "__main__":
    _selftest()
