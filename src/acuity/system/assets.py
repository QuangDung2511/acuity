# Where Acuity finds its bundled, read-only assets (models and sounds).
# ─────────────────────────────────────────────────────────────────
# Responsibilities:
#   • assets_dir(): the folder holding models/ and sounds/.
#
# Thread: any (pure path lookup, no state).
#
# Design:
#   • In a checkout or an editable install the assets are the repo's
#     assets/ folder.  A PyInstaller build bundles them under
#     sys._MEIPASS (its documented bundle root, _internal/ in a
#     one-folder build), where a path counted up from __file__ would
#     miss them.
#   • Qt-free, unlike paths.py: face_mesh uses it, and the pure
#     calibration module imports face_mesh.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import sys
from pathlib import Path

# src/acuity/system/assets.py -> the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]


def assets_dir() -> Path:
    """Return the folder holding the bundled ``models`` and ``sounds``."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "assets"
    return _REPO_ROOT / "assets"
