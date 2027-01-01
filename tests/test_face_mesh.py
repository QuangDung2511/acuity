# Tests for FaceMeshAnalyzer's blendshape readings.
# ─────────────────────────────────────────────────────────────────
# MediaPipe is stubbed where the analyzer creates its landmarker, so
# these run without a face or a camera.  The stub answers with the
# blendshape category names MediaPipe documents (the 52 ARKit names),
# which is what the analyzer must look up: a misspelled name would
# leave a debug-CSV column empty on every frame, with nothing failing.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import mediapipe as mp
import numpy as np
import pytest

from acuity.core.face_mesh import FaceMeshAnalyzer

_FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


class _StubLandmarker:
    """Answers every frame with one face and the given blendshapes."""

    def __init__(self, blendshapes: dict[str, float]) -> None:
        rng = np.random.default_rng(0)
        self._landmarks = [
            SimpleNamespace(x=float(x), y=float(y)) for x, y in rng.uniform(0.3, 0.7, (478, 2))
        ]
        self._blendshapes = [
            SimpleNamespace(category_name=name, score=score) for name, score in blendshapes.items()
        ]

    def detect_for_video(self, _image, _timestamp_ms):
        return SimpleNamespace(
            face_landmarks=[self._landmarks],
            face_blendshapes=[self._blendshapes] if self._blendshapes else [],
            facial_transformation_matrixes=[np.eye(4)],
        )

    def close(self) -> None:
        pass


def _process_one_frame(tmp_path, blendshapes: dict[str, float]):
    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"")
    stub = _StubLandmarker(blendshapes)
    with patch.object(mp.tasks.vision.FaceLandmarker, "create_from_options", return_value=stub):
        analyzer = FaceMeshAnalyzer(model_path=model)
    try:
        return analyzer.process(_FRAME)
    finally:
        analyzer.close()


def test_looking_down_is_read_per_eye_from_the_blendshapes(tmp_path):
    """The looking-down guard is tuned on these two values, so each must
    come from its own blendshape: eyes looking up, or the other eye's
    reading, must not stand in for it."""
    face = _process_one_frame(
        tmp_path,
        {
            "eyeBlinkLeft": 0.20,
            "eyeBlinkRight": 0.22,
            "eyeLookDownLeft": 0.71,
            "eyeLookDownRight": 0.64,
            "eyeLookUpLeft": 0.05,
            "eyeLookUpRight": 0.03,
        },
    )

    assert face.eye_look_down_left == pytest.approx(0.71)
    assert face.eye_look_down_right == pytest.approx(0.64)


def test_looking_down_is_none_when_the_model_reports_no_blendshapes(tmp_path):
    """No blendshapes means no evidence.  A 0.0 would read as eyes not
    looking down and put made-up frames into the tuning data."""
    face = _process_one_frame(tmp_path, {})

    assert face.face_detected is True
    assert face.eye_look_down_left is None
    assert face.eye_look_down_right is None
