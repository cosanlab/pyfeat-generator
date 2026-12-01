"""LivePortrait-backed live expression editing (experimental).

`LivePortraitSession` mirrors the `LiveEditSession` interface (`edit`, `edit_multi`, `reset`)
but renders with LivePortrait in self-reenactment mode: every frame is its own source and
the edit is a small delta on the implicit expression keypoints.
"""
from .session import LivePortraitSession  # noqa: F401
