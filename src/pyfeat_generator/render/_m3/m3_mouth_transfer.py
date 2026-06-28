#!/usr/bin/env python
"""Real-teeth transfer: transplant the person's OWN mouth interior (captured from a frame where they open
their mouth) into an edited mouth opening — the photorealistic, identity-matched alternative to synthetic
(PBR) or hallucinated (inpaint) teeth. Same 'route real content' principle as the skin texture transplant.

Mechanism: build a small fan over the inner-lip RING (+centroid); warp the captured open-frame mouth-interior
pixels onto the edited mouth geometry with a single-resample textured warp (render_textured)."""
from __future__ import annotations
import torch

from pyfeat_generator.render import dr  # backend dispatcher: nvdiffrast on CUDA, torch_raster/metal on MPS/CPU
from pyfeat_generator.render._m3.m3_edit_sharp import render_textured
from pyfeat_generator.render._m3.m3_mouth_interior import RING

def fan_tris(dev, n=len(RING)):
    return torch.tensor([[n, i, (i + 1) % n] for i in range(n)], dtype=torch.int32, device=dev)

def fan_verts(mesh):                                                # mesh (>=478,3) -> fan (RING + centroid) (n+1,3)
    rv = mesh[RING]; return torch.cat([rv, rv.mean(0, keepdim=True)], 0)

def mouth_open_score(mesh):
    """Inner-lip vertical aperture (upper vs lower ring y-spread) — pick the most-open frame to capture teeth."""
    rv = mesh[RING]; return float(rv[:, 1].max() - rv[:, 1].min())

def transfer_teeth(glctx, src_chip, src_mesh, dst_mesh, tri_fan=None):
    """Warp the source (open-mouth) frame's mouth interior onto the dst (edited) mouth geometry.
    src_chip (3,H,W); src_mesh/dst_mesh (>=478,3) chip coords. -> (teeth_rgb (3,H,W), mask (1,H,W))."""
    dev = src_chip.device
    if tri_fan is None: tri_fan = fan_tris(dev)
    sv = fan_verts(src_mesh)[:, :2].contiguous()                   # source ring image coords (where to sample)
    ev = fan_verts(dst_mesh).contiguous()                          # edited ring geometry (where to render)
    teeth, mask = render_textured(glctx, ev, sv, tri_fan, src_chip)    # mask is (H,W)
    return teeth, mask[None]                                           # (3,H,W), (1,H,W)
