# Tests for tools/check_plan_refs.py, the plan-reference check (rule 2).
# ─────────────────────────────────────────────────────────────────
# Seam: the script's command line, run from a throwaway project root,
# observed through its exit code and output. That is how CI and the
# pre-commit hook call it.
#
# The tags under test are built from two halves ("Tick" + "et 11"), so
# this file does not trip the check it tests when the repo is scanned.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "check_plan_refs.py"


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT)], cwd=root, capture_output=True, text=True, encoding="utf-8"
    )


@pytest.mark.parametrize(
    "ref", ["Tick" + "et 11", "tick" + "et 11", "Tick" + "et #11", "Tick" + "ets 06"]
)
def test_a_ticket_number_in_src_fails_and_names_file_and_line(tmp_path: Path, ref: str) -> None:
    # Tickets live in the gitignored plan, so a reader of the public repo
    # cannot follow the reference, however it is spelled.
    _write(tmp_path, "src/acuity/core/engine.py", f"x = 1\n# {ref} deletes this.\n")

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "src/acuity/core/engine.py:2" in result.stderr


@pytest.mark.parametrize("tag", ["F" + "R-10", "NF" + "R-3", "§" + "4"])
def test_a_predecessor_requirement_tag_fails(tmp_path: Path, tag: str) -> None:
    # The predecessor's spec is not in this repo; rule 2 asks for the
    # plain-language intent instead of the tag.
    _write(tmp_path, "tools/replay.py", f"# Meets {tag}.\n")

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "tools/replay.py:1" in result.stderr


@pytest.mark.parametrize("ref", ["Pha" + "se 7", "Pha" + "se 3c"])
def test_a_plan_phase_in_src_fails(tmp_path: Path, ref: str) -> None:
    # The port plan's phases are as private as its tickets.
    _write(tmp_path, "src/acuity/core/engine.py", f"# Kept for the rework ({ref}).\n")

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "src/acuity/core/engine.py:1" in result.stderr


@pytest.mark.parametrize("label", ["Pha" + "se 1: Calibration", "Pha" + "se 3c: Tracking"])
def test_a_step_label_in_src_passes(tmp_path: Path, label: str) -> None:
    # The pipeline names its own steps "Phase 1: ...", "Phase 2: ...";
    # the colon marks a label, not a pointer to the plan.
    _write(tmp_path, "src/acuity/core/cv_pipeline.py", f"# ── {label} ──\n")

    assert _run(tmp_path).returncode == 0


def test_a_phase_in_a_test_scenario_passes(tmp_path: Path) -> None:
    # Scripted video scenarios in tests talk about their own phases
    # ("still just the one from Phase 1"), so tests are not checked for it.
    _write(tmp_path, "tests/test_pipeline.py", "# still just the one from " + "Pha" + "se 1\n")

    assert _run(tmp_path).returncode == 0


def test_a_clean_tree_passes(tmp_path: Path) -> None:
    # Plain-language comments are what rule 2 asks for; they must not trip it.
    _write(tmp_path, "src/acuity/core/engine.py", "# The head-pose rework deletes these.\nx = 1\n")
    _write(tmp_path, "tools/replay.py", "# Replays a debug CSV through the engine.\n")
    _write(tmp_path, "tests/test_engine.py", "def test_x() -> None:\n    assert True\n")

    result = _run(tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""
