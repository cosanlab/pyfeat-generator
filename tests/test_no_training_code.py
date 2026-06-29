import importlib
import pathlib
import pytest
import pyfeat_generator

DROPPED = [
    "pyfeat_generator.render._m3.m3_refine",
    "pyfeat_generator.render._m3.m3_inpaint_v2",
    "pyfeat_generator.render._m3.m3_inpaint_v3",
    "pyfeat_generator.render._m3.m3_inpaint_v4",
    "pyfeat_generator.render._m3.m3_face_perceptual",
    "pyfeat_generator.render._m3.m3_edit_gallery",
    "pyfeat_generator.render._m3.m3_au_curated",
    "pyfeat_generator.render._m3.m3_gen_cnx2",
    "pyfeat_generator.render._m3.m3_texture",
]

# training-only identifiers that must not appear anywhere in the shipped source
TRAINING_TOKENS = ["VGGPerceptual", "PatchGAN", "FacePerceptual", "random_masks"]

# training-leftover path/framework markers that must not appear in any shipped .py
TRAINING_MARKERS = ["/scratch/", "wandb", "argparse"]


@pytest.mark.parametrize("mod", DROPPED)
def test_dropped_module_not_importable(mod):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(mod)


def test_no_training_tokens_in_source():
    pkg_dir = pathlib.Path(pyfeat_generator.__file__).parent
    offenders = []
    for py in pkg_dir.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        for tok in TRAINING_TOKENS:
            if tok in text:
                offenders.append(f"{py.relative_to(pkg_dir)}: {tok}")
    assert not offenders, "training symbols still shipped:\n" + "\n".join(offenders)


def test_no_training_markers_in_source():
    pkg_dir = pathlib.Path(pyfeat_generator.__file__).parent
    offenders = []
    for py in pkg_dir.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        for marker in TRAINING_MARKERS:
            if marker in text:
                offenders.append(f"{py.relative_to(pkg_dir)}: {marker}")
    assert not offenders, "training-leftover markers still shipped:\n" + "\n".join(offenders)
