# Tests for the CV pipeline thread running beside a timer, on recorded footage.
# ─────────────────────────────────────────────────────────────────
# Kept out of the pre-push suite: in a full local run this test
# crashes the process now and then with a native access violation
# while MediaPipe runs on the pipeline thread; on its own it passes.
# Run it by itself:  python -m pytest -q tests/test_timer_pipeline.py
# The cause is open (deferred-cleanups ticket).  CI has no private
# video, so there it always skips.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import time
from pathlib import Path

import pytest

from acuity.core.calibration import CalibrationResult
from acuity.core.timer import StructuredTimer

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_VIDEO_PATH = _PROJECT_ROOT / "tests" / "fixtures" / "private" / "test_full_session.mp4"
_FACE_MODEL = _PROJECT_ROOT / "assets" / "models" / "face_landmarker.task"
_POSE_MODEL = _PROJECT_ROOT / "assets" / "models" / "pose_landmarker.task"

_HAS_VIDEO = _VIDEO_PATH.exists()
_HAS_MODELS = _FACE_MODEL.exists() and _POSE_MODEL.exists()


# ═══════════════════════════════════════════════════════════════
#  FULL PIPELINE INTEGRATION — CVPipelineThread + timer
# ═══════════════════════════════════════════════════════════════


@pytest.mark.skipif(
    not (_HAS_VIDEO and _HAS_MODELS),
    reason="Requires test_full_session.mp4 and MediaPipe model files.",
)
class TestTimerWithCVPipeline:
    """Wire CVPipelineThread to read from video (monkeypatched
    CameraManager) and run a timer in parallel, verifying the
    full orchestration.
    """

    def test_pipeline_calibration_with_structured_timer(self, qtbot):
        """Start the real CVPipelineThread against video footage,
        let calibration complete, and verify a StructuredTimer
        can track the focus block in parallel.

        Intent: integration proof that the threaded pipeline and
        the GUI-thread timer co-exist without conflicts when
        driven by recorded footage.
        """
        import cv2

        from acuity.core.camera import CameraManager
        from acuity.core.cv_pipeline import CVPipelineThread

        video_cap = cv2.VideoCapture(str(_VIDEO_PATH))
        assert video_cap.isOpened()

        fps = video_cap.get(cv2.CAP_PROP_FPS) or 30.0
        for _ in range(int(3 * fps)):
            video_cap.read()

        # ── Monkeypatch CameraManager → video file ─────────────
        original_open = CameraManager.open
        original_read = CameraManager.read_frame
        original_release = CameraManager.release

        def fake_open(self, device_index=0):
            self._cap = video_cap
            self._device_index = device_index
            self._consecutive_failures = 0

        def fake_read(self):
            if self._cap is None:
                return False, None
            ret, frame = self._cap.read()
            return (True, frame) if ret else (False, None)

        def fake_release(self):
            self._cap = None
            self._device_index = -1
            self._consecutive_failures = 0

        CameraManager.open = fake_open
        CameraManager.read_frame = fake_read
        CameraManager.release = fake_release

        # Track pipeline events.
        calibration_results = []
        events_detected = []

        pipeline = CVPipelineThread(device_index=0)
        pipeline.calibration_complete.connect(calibration_results.append)
        pipeline.event_detected.connect(events_detected.append)

        timer = StructuredTimer(focus_m=1)
        tick_values = []
        timer.tick.connect(tick_values.append)

        try:
            pipeline.start()

            # Wait for calibration (up to 30s wall time).
            qtbot.waitUntil(
                lambda: len(calibration_results) > 0,
                timeout=30_000,
            )

            # Calibration done — start the focus timer.
            timer.start_focus()
            assert timer.is_running

            cal = calibration_results[0]
            assert isinstance(cal, CalibrationResult)
            assert cal.baseline_ear > 0.0

            # Let tracking run briefly.
            time.sleep(2)

            # Timer should have been ticking.
            assert timer.elapsed_s > 0.0

            # Stop everything.
            pipeline.stop()
            pipeline.wait(5000)
            timer.stop()

            assert not timer.is_running

        finally:
            CameraManager.open = original_open
            CameraManager.read_frame = original_read
            CameraManager.release = original_release
            timer.stop()
            pipeline.stop()
            pipeline.wait(5000)
            video_cap.release()
