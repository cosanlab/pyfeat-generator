Vendored from https://github.com/KwaiVGI/LivePortrait at commit 9b294b3 (MIT, see LICENSE).

Only the inference modules the renderer needs are included (the `src/` tree of that repository,
minus the cropper, the Gradio app, the animal model and the training-free pipelines). Files are
unmodified. To update: copy the same files from a newer checkout and re-run the Core ML export
(tools/export_liveportrait_coreml.py) if any network definition changed.
