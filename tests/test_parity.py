import numpy as np
import pytest
from PIL import Image
from conftest import MODELS_DIR, TEST_IMAGE


def _edit(editor_cls, device):
    ed = editor_cls(device=device, models_dir=MODELS_DIR)
    img = np.asarray(Image.open(TEST_IMAGE).convert("RGB"))
    # a deterministic AU edit through the multi-face path
    bbox = ed.detect_faces(img, min_score=0.9)[0]["bbox"]
    return ed.edit_frame_faces(img, [{
        "bbox": bbox, "aus": {"AU12": 3.0}, "blendshapes": None,
        "strength": 0.6, "mouth_mode": "inpaint_v6",
    }])


def test_pyfeat_generator_matches_original(device):
    from pyfeat_generator import FaceEditor as NewEditor
    from au_face_generation import FaceEditor as OldEditor

    new = _edit(NewEditor, device)
    old = _edit(OldEditor, device)

    assert new.shape == old.shape and new.dtype == old.dtype
    # Same code + same weights + same device → identical output.
    # Allow a 1-LSB tolerance for any nondeterministic kernel rounding.
    assert np.abs(new.astype(int) - old.astype(int)).max() <= 1, \
        "pyfeat_generator output diverges from au_face_generation"
