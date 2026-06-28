import pytest, torch

MODELS_DIR = "/Users/lukechang/Github/au_face_generation/models"
# A face image present in the private repo's test data; used read-only.
TEST_IMAGE = "/Users/lukechang/Github/au_face_generation/data/cfd/CFD-WF-001-003-N.jpg"


def _device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    return "cpu"


@pytest.fixture(scope="session")
def device():
    return _device()
