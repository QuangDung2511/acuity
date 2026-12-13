# Tests for the assets lookup (assets_dir).
# ─────────────────────────────────────────────────────────────────
# The face and pose models and the alert sounds load from this folder,
# both from a checkout and from the release build, so a wrong answer
# means no calibration and no alert sound.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import sys
from pathlib import Path

from acuity.system import assets


def test_assets_in_a_checkout_are_the_repo_assets_folder():
    """Run from a checkout or an editable install, the models and sounds
    the app loads are the ones in the repo's assets/ folder."""
    repo_assets = Path(__file__).resolve().parents[1] / "assets"

    assert assets.assets_dir() == repo_assets
    assert (assets.assets_dir() / "models" / "face_landmarker.task").is_file()


def test_assets_in_a_frozen_build_sit_in_the_bundle(tmp_path, monkeypatch):
    """A PyInstaller build unpacks bundled data under sys._MEIPASS (its
    documented bundle root), not next to the source files, so the release
    build finds its models and sounds there."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    assert assets.assets_dir() == tmp_path / "assets"
