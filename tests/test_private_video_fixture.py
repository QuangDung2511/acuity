# Guard: only conftest.py names the private video.
# ─────────────────────────────────────────────────────────────────
# Tests reach the private video through the private_video fixture,
# which skips them when the file is absent.  A test module that builds
# the path itself needs its own skip marker, and that marker can drift
# away from the test it guards (CI has no video, so the test then fails
# there).  This keeps the filename in conftest.py.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

from pathlib import Path

_TESTS = Path(__file__).resolve().parent
_VIDEO_NAME = "test_full_session" + ".mp4"  # split so this file does not match itself


def test_only_conftest_names_the_private_video():
    naming = sorted(
        path.name
        for path in _TESTS.rglob("*.py")
        if path.name != "conftest.py" and _VIDEO_NAME in path.read_text(encoding="utf-8")
    )
    assert naming == [], f"take the private_video fixture instead: {naming}"
