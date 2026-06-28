"""Editor — the consolidated geometry+control editing API (geometry phase output).

Ties the validated pieces into one usable interface:
  reconstruct(blendshapes) → pose-stripped 478 expression mesh
  edit(source, {control: value}, ...)  → edited expression mesh (delta-editor)

Core decoder = the owned-rig linear basis (disentangled BY CONSTRUCTION — 0 leakage, calibrated, no
weights to manage). The M2 nonlinear head is a drop-in upgrade (set `head=...`; same B-shaped output,
+0.04 R² + learned calibration). Edits can be specified in AU space (semantic, via the A map) or
blendshape space (full/fine geometry). Pose/gaze/jaw compose downstream (M3) — this returns the
canonical (pose-stripped) expression mesh; the §3 design re-applies pose as explicit SE(3).
"""
from __future__ import annotations

import numpy as np


class Editor:
    def __init__(self, rig_path: str):
        z = np.load(rig_path, allow_pickle=True)
        self.B = z["B"]                                  # (52,1434) blendshape→expr delta
        self.A = z["A"]                                  # (20,52)   AU→blendshape (muddy; prefer bs edits)
        self.neutral = z["neutral"]                      # (478,3)
        self.bs_names = list(z["bs_names"]); self.au_names = list(z["au_names"])
        self.bs_idx = {n: i for i, n in enumerate(self.bs_names)}
        self.au_idx = {n: i for i, n in enumerate(self.au_names)}
        self.head = None                                 # optional nonlinear M2 head (drop-in)
        self.au_head = None                              # optional counterfactual AU head (§6) — set via load_au_head
        self.pls_head = None                             # optional PLS geometry editor (entangled/co-activated) — load_pls_head

    # ---- counterfactual AU head (§6): clean single-factor AU→mesh-delta, disentangled by supervision ----
    def load_au_head(self, path: str):
        """Attach the CF AU head (models/au_head_cf.pt). Weights pulled to numpy (Editor stays torch-free)."""
        import torch                                     # transient: load only
        d = torch.load(path, map_location="cpu", weights_only=False)
        sd = d["state_dict"]
        ks = sorted({k.rsplit(".", 1)[0] for k in sd if k.endswith(".weight")},
                    key=lambda k: int(k.split(".")[-1]))
        self._au_layers = [(sd[k + ".weight"].numpy(), sd[k + ".bias"].numpy()) for k in ks]
        self._au_xm = np.asarray(d["xm"], np.float32); self._au_xs = np.asarray(d["xs"], np.float32)
        self._au_ysc = float(d["ysc"]); self.au_head = True
        g = d.get("au_gain")                             # per-AU intensity calibration (input scaling); 1.0 if absent
        self._au_gain = np.ones(20, np.float32) if g is None else np.asarray(g, np.float32)
        m = d.get("au_max")                              # per-AU strength cap (physical regime); +inf if absent
        self._au_max = np.full(20, np.inf, np.float32) if m is None else np.asarray(m, np.float32)
        return self

    def _au_mlp(self, x):                                # SiLU MLP forward (dropout=identity at eval)
        for W, b in self._au_layers[:-1]:
            x = x @ W.T + b; x = x * 0.5 * (1.0 + np.tanh(0.5 * x))   # SiLU via stable sigmoid (tanh form)
        W, b = self._au_layers[-1]
        return x @ W.T + b

    def _au_marginal(self, source_aus: np.ndarray, aus: dict) -> np.ndarray:
        """Single-factor mesh delta h(a+Δ)-h(a) for the requested AU edits (canonical 478×3 frame)."""
        a = np.asarray(source_aus, np.float32).copy(); ae = a.copy()
        for n, v in aus.items():
            i = self.au_idx[n]
            ae[i] += float(np.clip(v * self._au_gain[i], -self._au_max[i], self._au_max[i]))   # calibrated gain, capped to the physical regime
        xn0 = (a - self._au_xm) / self._au_xs; xn1 = (ae - self._au_xm) / self._au_xs
        delta = (self._au_mlp(xn1[None]) - self._au_mlp(xn0[None]))[0] * self._au_ysc
        return delta.reshape(478, 3)

    # ---- PLS geometry editor (entangled, co-activated → real-shaped expression geometry) ----
    # CF head = disentangled single-AU control (clean but thin). PLS = entangled: a single-AU input pulls in
    # the natural co-activation, giving real-shaped expression geometry. Validated as the geometry editor for
    # the appearance renderer (co-activated expression edits land on a held-out detector). Takes AU + pose +
    # AU×pose interactions (83 feats) → low-rank linear → mesh delta. Torch-free numpy, like the CF head.
    def load_pls_head(self, path: str):
        """Attach the PyTorch Procrustes-PLS (models/pls_torch.pt). Weights pulled to numpy."""
        import torch                                     # transient: load only
        d = torch.load(path, map_location="cpu", weights_only=False)
        sd = d["state_dict"]
        self._pls_W = sd["W.weight"].numpy()             # (rank, 83)
        self._pls_V = sd["V.weight"].numpy(); self._pls_Vb = sd["V.bias"].numpy()   # (1434,rank),(1434,)
        self._pls_aum = np.asarray(d["aum"], np.float32); self._pls_aus = np.asarray(d["aus"], np.float32)
        self._pls_pm = np.asarray(d["pm"], np.float32); self._pls_ps = np.asarray(d["ps"], np.float32)
        self._pls_ysc = float(d["ysc"]); self.pls_head = True
        return self

    def _pls_forward(self, au_std: np.ndarray, pose_std: np.ndarray) -> np.ndarray:
        feat = np.concatenate([au_std, pose_std, (au_std[:, None] * pose_std[None, :]).ravel()])   # [AU,pose,AU×pose] (83)
        return (feat @ self._pls_W.T) @ self._pls_V.T + self._pls_Vb

    def _pls_marginal(self, source_aus: np.ndarray, aus: dict, pose: np.ndarray | None = None) -> np.ndarray:
        """Co-activated expression mesh delta PLS(a+Δ,pose)-PLS(a,pose) for the AU edits (canonical 478×3)."""
        a = np.asarray(source_aus, np.float32).copy(); ae = a.copy()
        for n, v in aus.items(): ae[self.au_idx[n]] += float(v)          # entangled: no per-AU gain/cap, it co-activates
        po = np.zeros(3, np.float32) if pose is None else np.asarray(pose, np.float32)[:3]
        ps_ = (po - self._pls_pm) / self._pls_ps
        d0 = self._pls_forward((a - self._pls_aum) / self._pls_aus, ps_)
        d1 = self._pls_forward((ae - self._pls_aum) / self._pls_aus, ps_)
        return ((d1 - d0) * self._pls_ysc).reshape(478, 3)

    def _pls_forward_batch(self, au_std: np.ndarray, pose_std: np.ndarray) -> np.ndarray:
        """Batched _pls_forward. au_std (B,20), pose_std (B,3) -> (B,1434)."""
        inter = (au_std[:, :, None] * pose_std[:, None, :]).reshape(au_std.shape[0], -1)   # (B,60) AU×pose, row-major
        feat = np.concatenate([au_std, pose_std, inter], axis=1)                            # (B,83)
        return (feat @ self._pls_W.T) @ self._pls_V.T + self._pls_Vb

    def _pls_marginal_batch(self, source_aus: np.ndarray, aus: dict, pose: np.ndarray | None = None) -> np.ndarray:
        """Batched _pls_marginal. source_aus (B,20), pose (B,3)|None -> (B,478,3). aus dict is shared across the batch."""
        A = np.asarray(source_aus, np.float32).copy(); AE = A.copy()
        for n, v in aus.items(): AE[:, self.au_idx[n]] += float(v)
        B = A.shape[0]
        PO = np.zeros((B, 3), np.float32) if pose is None else np.asarray(pose, np.float32)[:, :3]
        ps_ = (PO - self._pls_pm) / self._pls_ps
        d0 = self._pls_forward_batch((A - self._pls_aum) / self._pls_aus, ps_)
        d1 = self._pls_forward_batch((AE - self._pls_aum) / self._pls_aus, ps_)
        return ((d1 - d0) * self._pls_ysc).reshape(B, 478, 3)

    # ---- geometry ----
    def _decode(self, bs: np.ndarray) -> np.ndarray:
        """blendshape coefs (52,) → 478×3 expression mesh (neutral + basis)."""
        if self.head is not None:
            delta = self.head(bs)                        # nonlinear upgrade
        else:
            delta = bs @ self.B                          # disentangled linear basis
        return self.neutral + delta.reshape(478, 3)

    def reconstruct(self, blendshapes: np.ndarray) -> np.ndarray:
        return self._decode(np.asarray(blendshapes, np.float32))

    # ---- editing (delta-editor; no-edit ⇒ exact reconstruction) ----
    def edit(self, source_blendshapes: np.ndarray, *,
             blendshapes: dict | None = None, aus: dict | None = None,
             source_aus: np.ndarray | None = None, pose: np.ndarray | None = None,
             au_editor: str = "cf") -> np.ndarray:
        """Edit a source by setting blendshape and/or AU targets; returns the edited mesh.

        blendshapes: {name: value} direct geometric edits (clean).
        aus:         {name: value} semantic FACS edits. Routing of AU edits (needs `source_aus`):
                       au_editor="cf"  → disentangled single-factor CF head (clean control; thin expression)
                       au_editor="pls" → entangled PLS: co-activated, real-shaped expression geometry
                                         (the appearance-renderer editor; pass `pose` for pose-correct edits)
                     Falls back to the muddy A map if the requested head isn't loaded / no source_aus.
        """
        bs = np.asarray(source_blendshapes, np.float32).copy()
        if blendshapes:
            for n, v in blendshapes.items():
                bs[self.bs_idx[n]] = v
        mesh = self._decode(bs)
        if aus:
            if au_editor == "pls" and self.pls_head is not None and source_aus is not None:
                mesh = mesh + self._pls_marginal(source_aus, aus, pose)   # co-activated PLS expression delta
            elif self.au_head is not None and source_aus is not None:
                mesh = mesh + self._au_marginal(source_aus, aus)         # clean CF-head single-factor delta
            else:
                d_au = np.zeros(20, np.float32)
                for n, v in aus.items():                 # fallback: AU edit routed via the muddy A map
                    d_au[self.au_idx[n]] += v
                mesh = self._decode(bs + d_au @ self.A)
        return mesh


if __name__ == "__main__":  # quick self-test
    import sys
    ed = Editor(sys.argv[1] if len(sys.argv) > 1 else
                "/Storage/Projects/pyfeat_generator/models/owned_rig.npz")
    src = np.zeros(52, np.float32)
    base = ed.reconstruct(src)
    smiled = ed.edit(src, blendshapes={"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8})
    d = np.linalg.norm(smiled - base, axis=1)
    ymid = np.median(ed.neutral[:, 1]); lower = ed.neutral[:, 1] > ymid
    print(f"edit mouthSmile → moved {(d > 1e-4).sum()} verts, "
          f"{(d[lower].sum()/d.sum())*100:.0f}% of motion in lower face (smile = lower ✓)")
