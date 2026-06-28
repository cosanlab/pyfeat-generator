"""Weight resolver: prefers local models_dir, falls back to HuggingFace Hub."""
import json
import os

with open(os.path.join(os.path.dirname(__file__), "model_manifest.json"), encoding="utf-8") as _f:
    _MANIFEST = json.load(_f)


def resolve_weight(name, models_dir=None):
    """Return a local path to a model weight file.

    If *models_dir* is given and ``models_dir/<file>`` exists, return that path.
    Otherwise fetch from HuggingFace Hub using the pinned repo/revision in the
    manifest (cached by huggingface_hub).
    """
    entry = _MANIFEST[name]
    if models_dir:
        local = os.path.join(models_dir, entry["file"])
        if os.path.exists(local):
            return local
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        repo_id=entry["repo_id"],
        filename=entry["file"],
        revision=entry["revision"],
    )
