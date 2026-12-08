# Tests for distraction engine.
# ─────────────────────────────────────────────────────────────────
# Two layers:
#   1. Unit tests   — synthetic FaceResult, mock time
#   2. Integration  — real video + FaceMeshAnalyzer (skipped if
#                     fixtures/models are missing)
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from acuity.core.distraction_engine import (
    DistractionEngine,
    DistractionEvent,
    _clamp,
)
from acuity.core.face_mesh import FaceResult
from acuity.core.foreground_state import ForegroundState
from acuity.core.presence import PresenceState
from acuity.utils.angles import matrix_to_pitch_yaw_deg
from acuity.utils.constants import (
    EVENT_DISTRACTION_POSE,
    HEAD_POSE_THRESHOLD_DEFAULT_S,
    HEAD_POSE_THRESHOLD_MAX_S,
    HEAD_POSE_THRESHOLD_MIN_S,
)

# ── Paths ───────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_VIDEO_PATH = _PROJECT_ROOT / "tests" / "fixtures" / "private" / "test_full_session.mp4"
_FACE_MODEL = _PROJECT_ROOT / "assets" / "models" / "face_landmarker.task"

_HAS_VIDEO = _VIDEO_PATH.exists()
_HAS_MODELS = _FACE_MODEL.exists()


# ── Helpers ─────────────────────────────────────────────────────


def _make_face(
    pitch: float = 0.0,
    yaw: float = 0.0,
    detected: bool = True,
    pnp_pitch: float = 0.0,
    pnp_yaw: float = 0.0,
) -> FaceResult:
    """Create a FaceResult with sensible defaults.

    ``pitch`` and ``yaw`` are the matrix head angles the engine reads
    (``head_pitch`` / ``head_yaw``); ``pnp_pitch`` / ``pnp_yaw`` fill the
    solvePnP fields the fatigue engine keeps using.
    """
    return FaceResult(
        ear_left=0.30,
        ear_right=0.30,
        ear_avg=0.30,
        mar=0.0,
        pitch=pnp_pitch,
        yaw=pnp_yaw,
        roll=0.0,
        face_detected=detected,
        head_pitch=pitch,
        head_yaw=yaw,
    )


_NEUTRAL_FACE = _make_face()
_NO_FACE = _make_face(detected=False)

# A face looking well away from baseline (55° deviation > 50° pitch tolerance)
_DEVIATED_FACE = _make_face(pitch=55.0, yaw=0.0)


def _make_engine_with_mock_time(
    head_pose_threshold_s: float = 5.0,
    baseline_pitch: float = 0.0,
    baseline_yaw: float = 0.0,
    callback=None,
):
    """Create a DistractionEngine with a mock clock.

    Returns (engine, advance_time_fn, patcher).  Call advance(seconds)
    to move the mock clock forward.
    """
    fake_time = [100.0]

    patcher = patch("acuity.core.distraction_engine.time")
    mock_time = patcher.start()
    mock_time.monotonic = lambda: fake_time[0]
    mock_time.time = lambda: fake_time[0]  # for DistractionEvent.timestamp

    # The timer tests use short thresholds to keep their arithmetic
    # small; the user-facing minimum is covered by TestDistractionEngineInit.
    with patch("acuity.core.distraction_engine.HEAD_POSE_THRESHOLD_MIN_S", 0.0):
        engine = DistractionEngine(
            baseline_pitch=baseline_pitch,
            baseline_yaw=baseline_yaw,
            head_pose_threshold_s=head_pose_threshold_s,
            callback=callback,
        )

    def advance(seconds: float) -> None:
        fake_time[0] += seconds

    return engine, advance, patcher


# ═══════════════════════════════════════════════════════════════
#  UNIT TESTS — synthetic data, no external dependencies
# ═══════════════════════════════════════════════════════════════


class TestClampHelper:
    """Tests for the _clamp utility."""

    def test_value_within_range(self):
        assert _clamp(10.0, 5.0, 300.0) == 10.0

    def test_value_below_min(self):
        assert _clamp(1.0, 5.0, 300.0) == 5.0

    def test_value_above_max(self):
        assert _clamp(999.0, 5.0, 300.0) == 300.0

    def test_value_equals_bounds(self):
        assert _clamp(5.0, 5.0, 300.0) == 5.0
        assert _clamp(300.0, 5.0, 300.0) == 300.0


class TestDistractionEngineInit:
    """Tests for engine initialisation and threshold clamping."""

    def test_default_thresholds(self):
        """Engine must use spec defaults when no overrides given."""
        engine = DistractionEngine(baseline_pitch=0.0, baseline_yaw=0.0)
        assert engine.head_pose_threshold_s == HEAD_POSE_THRESHOLD_DEFAULT_S

    def test_threshold_clamping_below_min(self):
        """Thresholds below spec minimum must be clamped upward."""
        engine = DistractionEngine(
            baseline_pitch=0.0,
            baseline_yaw=0.0,
            head_pose_threshold_s=1.0,  # below the minimum
        )
        assert engine.head_pose_threshold_s == HEAD_POSE_THRESHOLD_MIN_S

    def test_threshold_clamping_above_max(self):
        """Thresholds above spec maximum must be clamped downward."""
        engine = DistractionEngine(
            baseline_pitch=0.0,
            baseline_yaw=0.0,
            head_pose_threshold_s=999.0,  # above max 300s
        )
        assert engine.head_pose_threshold_s == HEAD_POSE_THRESHOLD_MAX_S

    def test_threshold_setter_clamps(self):
        """Runtime threshold updates via properties must also clamp."""
        engine = DistractionEngine(baseline_pitch=0.0, baseline_yaw=0.0)
        engine.head_pose_threshold_s = 1.0
        assert engine.head_pose_threshold_s == HEAD_POSE_THRESHOLD_MIN_S


class TestHeadPoseTimer:
    """Tests for the head-pose deviation timer (Trigger A)."""

    def test_no_fire_below_threshold(self):
        """Timer must NOT fire if deviation lasts less than threshold
        (intent: brief glances are not distractions)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # Deviate for 4 seconds (< 5s threshold)
            engine.update(_DEVIATED_FACE)
            advance(4.0)
            engine.update(_DEVIATED_FACE)

            assert len(events) == 0

            # Clear the deviation
            advance(0.1)
            engine.update(_NEUTRAL_FACE)
            assert len(events) == 0
        finally:
            patcher.stop()

    def test_fires_at_threshold(self):
        """Timer must fire exactly once when deviation duration reaches
        threshold (intent: sustained looking away = distraction)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_DEVIATED_FACE)
            advance(5.0)
            engine.update(_DEVIATED_FACE)

            assert len(events) == 1
            assert events[0].event_type == EVENT_DISTRACTION_POSE
            assert events[0].duration == pytest.approx(5.0)
        finally:
            patcher.stop()

    def test_fires_only_once_per_episode(self):
        """After firing, continued deviation must NOT fire again
        (intent: one alert per distraction episode, not per frame)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_DEVIATED_FACE)
            advance(5.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 1

            # Continue deviating for 10 more seconds
            advance(10.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 1  # still just one
        finally:
            patcher.stop()

    def test_fires_again_after_clear_and_recur(self):
        """After the deviation clears and recurs, a new event must
        fire (intent: separate distraction episodes produce separate events)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # First episode
            engine.update(_DEVIATED_FACE)
            advance(5.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 1

            # Clear
            advance(1.0)
            engine.update(_NEUTRAL_FACE)

            # Second episode
            advance(0.1)
            engine.update(_DEVIATED_FACE)
            advance(5.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 2
            assert events[1].event_type == EVENT_DISTRACTION_POSE
        finally:
            patcher.stop()

    def test_no_deviation_when_face_not_detected(self):
        """If face is not detected and no presence signal is provided
        (defaults to PRESENT), the head-pose timer must NOT start.
        Without presence fusion, face-lost falls through to the
        face_detected=False branch which returns not-deviated."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_NO_FACE)
            advance(10.0)
            engine.update(_NO_FACE)
            assert len(events) == 0
        finally:
            patcher.stop()

    def test_yaw_deviation_triggers(self):
        """Yaw-only deviation (looking left/right) must also trigger
        the timer."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # 45° yaw > 40° yaw tolerance
            yaw_face = _make_face(pitch=0.0, yaw=45.0)
            engine.update(yaw_face)
            advance(5.0)
            engine.update(yaw_face)
            assert len(events) == 1
            assert events[0].event_type == EVENT_DISTRACTION_POSE
        finally:
            patcher.stop()

    def test_within_tolerance_no_trigger(self):
        """Deviation within tolerance must NOT start the timer
        (intent: small head movements are natural, not distractions)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # 10° pitch < 20° pitch tolerance, 5° yaw < 15° yaw tolerance
            slight_face = _make_face(pitch=10.0, yaw=5.0)
            engine.update(slight_face)
            advance(20.0)
            engine.update(slight_face)
            assert len(events) == 0
        finally:
            patcher.stop()


class TestSplitTolerance:
    """Tests for separate pitch/yaw tolerance thresholds."""

    def test_pitch_within_yaw_beyond(self):
        """Yaw exceeding its tolerance (40°) should trigger even if
        pitch is within its (higher, 50°) tolerance."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # pitch=10° < 50° pitch_tol, yaw=45° > 40° yaw_tol
            face = _make_face(pitch=10.0, yaw=45.0)
            engine.update(face)
            advance(5.0)
            engine.update(face)
            assert len(events) == 1
        finally:
            patcher.stop()

    def test_pitch_beyond_yaw_within(self):
        """Pitch exceeding its tolerance (50°) should trigger even if
        yaw is within its tolerance."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # pitch=55° > 50° pitch_tol, yaw=5° < 40° yaw_tol
            face = _make_face(pitch=55.0, yaw=5.0)
            engine.update(face)
            advance(5.0)
            engine.update(face)
            assert len(events) == 1
        finally:
            patcher.stop()

    def test_both_within_no_trigger(self):
        """Both pitch and yaw within their respective tolerances
        should not trigger."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # pitch=15° < 50° pitch_tol, yaw=10° < 40° yaw_tol
            face = _make_face(pitch=15.0, yaw=10.0)
            engine.update(face)
            advance(20.0)
            engine.update(face)
            assert len(events) == 0
        finally:
            patcher.stop()


class TestReset:
    """Tests for the reset() and set_baselines() methods."""

    def test_reset_clears_timers(self):
        """reset() must zero the timer so no event fires from
        the prior episode."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_DEVIATED_FACE)
            advance(2.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 0

            # Reset mid-episode
            engine.reset()
            assert engine.pose_elapsed_s == 0.0

            # First update after reset starts a fresh timer at this instant:
            # 4 s since the new start (6 s since the first) < 5 s threshold.
            engine.update(_DEVIATED_FACE)
            advance(4.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 0
        finally:
            patcher.stop()

    def test_reset_prevents_pause_gap_from_firing(self):
        """A pause is a gap between update() calls, not distraction time.

        The timer anchors its episode to an absolute monotonic value,
        so without the reset CVPipelineThread performs on the pause edge,
        a condition that is still true at resume reports the whole pause
        as its elapsed time and fires on the first frame back.
        """
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # Head turned when the user hits Pause.
            engine.update(_DEVIATED_FACE)
            engine.reset()  # pause edge
            advance(600.0)  # ten-minute pause

            # Still deviated on resume.
            engine.update(_DEVIATED_FACE)
            assert len(events) == 0
            assert engine.pose_elapsed_s == 0.0

            # Episodes are timed from the resume, not from the pause.
            advance(4.0)
            engine.update(_DEVIATED_FACE)
            pose_events = [e for e in events if e.event_type == EVENT_DISTRACTION_POSE]
            assert len(pose_events) == 0
        finally:
            patcher.stop()

    def test_set_baselines_resets_timers(self):
        """set_baselines() must reset timers (intent: after re-calibration,
        stale timer state from the old baseline is meaningless)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_DEVIATED_FACE)
            advance(4.0)
            engine.update(_DEVIATED_FACE)

            # Re-calibrate — the 30° deviation becomes the new baseline
            engine.set_baselines(baseline_pitch=30.0, baseline_yaw=0.0)

            # _DEVIATED_FACE (pitch=30°) is now within tolerance
            advance(10.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 0
        finally:
            patcher.stop()


class TestPresenceNoFace:
    """Tests for PRESENT_NO_FACE (body visible, face not).

    These tests verify that the distraction engine correctly treats
    PRESENT_NO_FACE as "user is looking away" — the head-pose timer
    must run during this state.
    """

    def test_timer_starts_during_present_no_face(self):
        """If presence is PRESENT_NO_FACE, head-pose timer must start
        even though face_detected=False (intent: user is there but
        looking away = distraction, not absence)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)
            advance(5.0)
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)
            assert len(events) == 1
            assert events[0].event_type == EVENT_DISTRACTION_POSE
        finally:
            patcher.stop()

    def test_timer_continues_from_deviated_through_present_no_face(self):
        """If user was deviated (face visible) then face is lost while
        pose remains, timer must continue seamlessly."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # 3s of face-visible deviation
            engine.update(_DEVIATED_FACE, PresenceState.PRESENT)
            advance(3.0)
            engine.update(_DEVIATED_FACE, PresenceState.PRESENT)

            # Face lost, pose remains — timer should continue
            advance(2.0)
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)

            # Total elapsed = 5s → should fire
            assert len(events) == 1
            assert events[0].event_type == EVENT_DISTRACTION_POSE
        finally:
            patcher.stop()

    def test_timer_resets_on_absent(self):
        """When presence transitions to ABSENT, timer must reset
        (intent: user left, distraction episode ends)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)
            advance(3.0)
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)

            # Transition to ABSENT — timer should reset
            advance(0.1)
            engine.update(_NO_FACE, PresenceState.ABSENT)
            assert engine.pose_elapsed_s == 0.0

            # Even after more time at ABSENT, no event
            advance(10.0)
            engine.update(_NO_FACE, PresenceState.ABSENT)
            assert len(events) == 0
        finally:
            patcher.stop()

    def test_present_no_face_to_present_neutral(self):
        """Face returns at neutral position — timer must reset
        (intent: user looked back at screen)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)
            advance(3.0)
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)

            # Face returns, neutral — user is looking at screen again
            advance(0.1)
            engine.update(_NEUTRAL_FACE, PresenceState.PRESENT)
            assert engine.pose_elapsed_s == 0.0
            assert len(events) == 0
        finally:
            patcher.stop()

    def test_present_no_face_to_present_deviated(self):
        """Face returns while deviated — timer continues seamlessly."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)
            advance(3.0)
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)

            # Face returns, still deviated
            advance(2.0)
            engine.update(_DEVIATED_FACE, PresenceState.PRESENT)

            # Total = 5s → should fire
            assert len(events) == 1
        finally:
            patcher.stop()


class TestElapsedProperties:
    """Tests for pose_elapsed_s."""

    def test_idle_elapsed_is_zero(self):
        engine, _, patcher = _make_engine_with_mock_time()
        try:
            assert engine.pose_elapsed_s == 0.0
        finally:
            patcher.stop()

    def test_elapsed_advances_during_deviation(self):
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=100.0,
        )
        try:
            engine.update(_DEVIATED_FACE)
            advance(7.0)
            assert engine.pose_elapsed_s == pytest.approx(7.0)
        finally:
            patcher.stop()

    def test_elapsed_resets_on_clear(self):
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=100.0,
        )
        try:
            engine.update(_DEVIATED_FACE)
            advance(5.0)
            engine.update(_NEUTRAL_FACE)
            assert engine.pose_elapsed_s == 0.0
        finally:
            patcher.stop()


class TestCallbackBehaviour:
    """Tests for callback dispatch edge cases."""

    def test_no_callback_does_not_raise(self):
        """Engine with callback=None must log-only, not crash."""
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=None,
        )
        try:
            engine.update(_DEVIATED_FACE)
            advance(5.0)
            engine.update(_DEVIATED_FACE)
            # No exception = pass
        finally:
            patcher.stop()

    def test_event_has_correct_fields(self):
        """DistractionEvent must carry the correct event_type,
        duration, and a wall-clock timestamp."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_DEVIATED_FACE)
            advance(5.5)
            engine.update(_DEVIATED_FACE)

            assert len(events) == 1
            e = events[0]
            assert e.event_type == EVENT_DISTRACTION_POSE
            assert e.duration == pytest.approx(5.5)
            assert isinstance(e.timestamp, float)
        finally:
            patcher.stop()


class TestReprString:
    """Tests for __repr__ output."""

    def test_repr_contains_class_name(self):
        engine = DistractionEngine(baseline_pitch=0.0, baseline_yaw=0.0)
        assert "DistractionEngine" in repr(engine)

    def test_repr_contains_thresholds(self):
        engine = DistractionEngine(
            baseline_pitch=0.0,
            baseline_yaw=0.0,
            head_pose_threshold_s=15.0,
        )
        r = repr(engine)
        assert "15s" in r


class TestDeskWritingMode:
    """Tests for the desk-writing mode toggle.

    When enabled, the head-pose timer (Trigger A) must be entirely
    suppressed — including during PRESENT_NO_FACE.
    """

    def test_pose_suppressed_when_enabled(self):
        """Head-pose deviation must NOT fire when desk_writing_mode=True
        (intent: looking down at a notebook is not a distraction)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.desk_writing_mode = True

            engine.update(_DEVIATED_FACE)
            advance(10.0)
            engine.update(_DEVIATED_FACE)

            pose_events = [e for e in events if e.event_type == EVENT_DISTRACTION_POSE]
            assert len(pose_events) == 0
        finally:
            patcher.stop()

    def test_present_no_face_suppressed_when_enabled(self):
        """PRESENT_NO_FACE must NOT trigger the pose timer during
        desk_writing_mode (intent: face lost because user is writing
        at desk, not because they left)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.desk_writing_mode = True

            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)
            advance(10.0)
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)

            pose_events = [e for e in events if e.event_type == EVENT_DISTRACTION_POSE]
            assert len(pose_events) == 0
        finally:
            patcher.stop()

    def test_runtime_toggle_on_and_off(self):
        """Toggling desk_writing_mode at runtime must immediately take
        effect (intent: user can switch modes mid-session)."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # Phase 1: mode OFF — deviation should fire normally
            engine.update(_DEVIATED_FACE)
            advance(5.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 1

            # Clear deviation for a clean slate
            advance(0.1)
            engine.update(_NEUTRAL_FACE)

            # Phase 2: turn mode ON — deviation should NOT fire
            engine.desk_writing_mode = True
            advance(0.1)
            engine.update(_DEVIATED_FACE)
            advance(10.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 1  # still just the one from Phase 1

            # Phase 3: turn mode OFF — deviation should fire again
            engine.desk_writing_mode = False
            advance(0.1)
            engine.update(_DEVIATED_FACE)
            advance(5.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 2
            assert events[1].event_type == EVENT_DISTRACTION_POSE
        finally:
            patcher.stop()

    def test_toggle_resets_stale_pose_timer(self):
        """Enabling desk_writing_mode must reset the pose timer to avoid
        a stale timer firing immediately when the mode is later disabled."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # Build up 4s of pose deviation (just under threshold)
            engine.update(_DEVIATED_FACE)
            advance(4.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 0

            # Enable desk writing mode — should reset pose timer
            engine.desk_writing_mode = True
            assert engine.pose_elapsed_s == 0.0

            # Disable and start fresh — needs full 5s to fire
            engine.desk_writing_mode = False
            engine.update(_DEVIATED_FACE)
            advance(4.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 0  # 4s < 5s threshold

            advance(1.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 1  # now at 5s
        finally:
            patcher.stop()

    def test_init_with_desk_writing_mode_true(self):
        """Engine constructed with desk_writing_mode=True must suppress
        pose events from the start."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            # Manually set via internal to simulate constructor param
            # (the helper doesn't expose desk_writing_mode yet)
            engine._desk_writing_mode = True

            engine.update(_DEVIATED_FACE)
            advance(10.0)
            engine.update(_DEVIATED_FACE)

            pose_events = [e for e in events if e.event_type == EVENT_DISTRACTION_POSE]
            assert len(pose_events) == 0
        finally:
            patcher.stop()


# ═══════════════════════════════════════════════════════════════
#  INTEGRATION TEST — real video + MediaPipe model
# ═══════════════════════════════════════════════════════════════


@pytest.mark.skipif(
    not (_HAS_VIDEO and _HAS_MODELS),
    reason="Requires test_full_session.mp4 and face_landmarker.task model.",
)
def _face_from_matrix(rotation: np.ndarray, pnp_pitch: float = 0.0) -> FaceResult:
    """A FaceResult whose head angles come from a synthetic face transform."""
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = [0.0, -2.0, -45.0]
    head_pitch, head_yaw = matrix_to_pitch_yaw_deg(m)
    return _make_face(pitch=head_pitch, yaw=head_yaw, pnp_pitch=pnp_pitch)


def _rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


class TestMatrixHeadPose:
    """The engine judges the matrix head angles, not the solvePnP ones."""

    def test_mirror_flip_reading_stays_within_tolerance(self):
        """solvePnP could land on the mirror solution and read a frontal
        face as about -167° pitch, which sat 167° from any baseline and
        fired a false 'looking away'.  The matrix angle for the same face
        (a slight 8° nod) stays inside the 50° pitch tolerance."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=10.0,
            callback=events.append,
        )
        try:
            face = _face_from_matrix(_rot_x(8.0), pnp_pitch=-167.0)
            for _ in range(60):
                engine.update(face)
                advance(1.0)
            assert events == []
        finally:
            patcher.stop()

    def test_sideways_lean_does_not_trigger(self):
        """Leaning sideways rolls the head while the face still points at
        the screen.  With no torso term, nothing turns a lean into a
        'looking down' reading, so a minute of leaning fires nothing."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=10.0,
            callback=events.append,
        )
        try:
            leaning = _face_from_matrix(_rot_z(35.0) @ _rot_x(5.0))
            for _ in range(60):
                engine.update(leaning)
                advance(1.0)
            assert events == []
        finally:
            patcher.stop()

    def test_a_real_look_down_still_fires(self):
        """The fix must not blind the engine: a 60° downward look, read
        through the same matrix path, fires after the threshold."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=10.0,
            callback=events.append,
        )
        try:
            looking_down = _face_from_matrix(_rot_x(60.0))
            engine.update(looking_down)
            advance(10.0)
            engine.update(looking_down)
            assert len(events) == 1
        finally:
            patcher.stop()


class TestEventReason:
    """The event says why it fired, so the review and insights can tell
    a turned head from a face the camera lost."""

    def test_head_turn_reason(self):
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_make_face(yaw=60.0))
            advance(5.0)
            engine.update(_make_face(yaw=60.0))
            assert [e.reason for e in events] == ["head_turn"]
        finally:
            patcher.stop()

    def test_face_lost_reason(self):
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)
            advance(5.0)
            engine.update(_NO_FACE, PresenceState.PRESENT_NO_FACE)
            assert [e.reason for e in events] == ["face_lost"]
        finally:
            patcher.stop()


class TestForegroundFusion:
    """While the window tracker reports an unfocused app it owns the
    distraction episode, so head pose must not raise a second alert for
    the same distraction."""

    def test_no_fire_while_unfocused(self):
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.foreground_state = ForegroundState.UNFOCUSED
            for _ in range(60):
                engine.update(_DEVIATED_FACE)
                advance(1.0)
            assert events == []
        finally:
            patcher.stop()

    @pytest.mark.parametrize(
        "state", [ForegroundState.FOCUS, ForegroundState.NEUTRAL, ForegroundState.UNKNOWN]
    )
    def test_fires_normally_when_not_unfocused(self, state):
        """FOCUS, NEUTRAL (lock screen, Acuity itself) and UNKNOWN (no
        tracker or no rules) leave head pose as the only detector."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.foreground_state = state
            engine.update(_DEVIATED_FACE)
            advance(5.0)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 1
        finally:
            patcher.stop()

    def test_paused_timer_resumes_rather_than_resets(self):
        """6 s turned away, 30 s on an unfocused app, then back: the
        episode picks up at 6 s.  It fires 4 s later with 10 s counted,
        neither restarting from zero nor counting the paused 30 s."""
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=10.0,
            callback=events.append,
        )
        try:
            engine.update(_DEVIATED_FACE)
            advance(6.0)
            engine.update(_DEVIATED_FACE)

            engine.foreground_state = ForegroundState.UNFOCUSED
            for _ in range(30):
                engine.update(_DEVIATED_FACE)
                advance(1.0)
            assert events == []
            assert engine.pose_elapsed_s == pytest.approx(6.0)

            engine.foreground_state = ForegroundState.FOCUS
            engine.update(_DEVIATED_FACE)
            advance(3.9)
            engine.update(_DEVIATED_FACE)
            assert events == []
            advance(0.1)
            engine.update(_DEVIATED_FACE)
            assert len(events) == 1
            assert events[0].duration == pytest.approx(10.0)
        finally:
            patcher.stop()

    def test_desk_writing_still_suppresses_under_focus(self):
        events = []
        engine, advance, patcher = _make_engine_with_mock_time(
            head_pose_threshold_s=5.0,
            callback=events.append,
        )
        try:
            engine.foreground_state = ForegroundState.FOCUS
            engine.desk_writing_mode = True
            engine.update(_DEVIATED_FACE)
            advance(30.0)
            engine.update(_DEVIATED_FACE)
            assert events == []
        finally:
            patcher.stop()


class TestDistractionEngineIntegration:
    """Run DistractionEngine against the recorded test video.

    Segment map (from record_test_video.py, with 3s pre-roll):
      3s – 18s  │ Segment 1 — Calibration (straight)
     18s – 26s  │ Segment 2 — Sub-threshold head turn
     26s – 46s  │ Segment 3 — Head-pose distraction (20s looking down)
     46s – 56s  │ Segment 4 — Phone distraction (10s)
     56s – 64s  │ Segment 5 — Recovery
    """

    def test_head_pose_distraction_from_video(self):
        """Feed calibration frames (segment 1) to establish baselines,
        then feed segment 3 (sustained looking down) through the engine
        and verify that a Distraction_Pose event fires.

        Note: frames are processed faster than real-time, so we mock
        time.monotonic() to advance by 1/fps per frame (simulating
        real-time playback) so the engine's threshold timers work.
        """
        import cv2

        from acuity.core.calibration import CalibrationRunner
        from acuity.core.face_mesh import FaceMeshAnalyzer

        cap = cv2.VideoCapture(str(_VIDEO_PATH))
        assert cap.isOpened(), f"Cannot open test video: {_VIDEO_PATH}"

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_duration = 1.0 / fps
        face_analyzer = FaceMeshAnalyzer()

        try:
            # ── Phase 1: Skip pre-roll (3s) ─────────────────────
            preroll_frames = int(3 * fps)
            for _ in range(preroll_frames):
                cap.read()

            # ── Phase 2: Calibrate from segment 1 (3s–18s) ──────
            # Use a short window. CalibrationRunner uses time.monotonic() internally,
            # and frames process faster than real-time. A 1.0s window ensures it
            # finishes even on very fast machines processing 450 frames quickly.
            cal_runner = CalibrationRunner(duration_s=1.0)
            cal_frames = int(15 * fps)  # full segment 1
            frames_consumed = 0
            for _ in range(cal_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                face_result = face_analyzer.process(frame)
                cal_runner.feed(face_result)
                frames_consumed += 1
                if cal_runner.is_complete:
                    break

            assert cal_runner.is_complete, (
                f"Calibration did not complete after {frames_consumed} frames "
                f"(elapsed={cal_runner.elapsed_s:.1f}s)."
            )
            cal = cal_runner.result

            # ── Phase 3: Create engine with mocked video-time ────
            # Mock time so that each update() call advances by
            # exactly one frame duration, simulating real-time.
            #
            # Use a 2s threshold: the video's deviation windows are
            # brief (~2-3s) because MediaPipe loses face tracking
            # when the head is tilted too far down.
            fake_time = [1000.0]  # arbitrary start
            time_patcher = patch("acuity.core.distraction_engine.time")
            mock_time = time_patcher.start()
            mock_time.monotonic = lambda: fake_time[0]
            mock_time.time = lambda: fake_time[0]

            events: list[DistractionEvent] = []
            deviation_seen = False  # track if _is_head_deviated ever fired
            engine = DistractionEngine(
                baseline_pitch=cal.baseline_head_pitch_m,
                baseline_yaw=cal.baseline_head_yaw_m,
                head_pose_threshold_s=HEAD_POSE_THRESHOLD_MIN_S,
                # Explicit tolerances rather than the production
                # defaults (pitch 50°, yaw 40°).  Measured on the matrix
                # angles over segments 2-4 of this fixture, the
                # subject's look-away peaks at ~24° pitch / ~16° yaw
                # from baseline, and the longest run past 15° / 10°
                # lasts ~2.4 s, so the shipped tolerances are never
                # crossed and the video is judged on its content.
                head_pose_pitch_tolerance_deg=15.0,
                head_pose_yaw_tolerance_deg=10.0,
                callback=events.append,
            )
            # Override internal threshold for the test because the video's
            # continuous deviation window is only ~2-3s before face tracking
            # is lost (looking too far down). This bypasses the minimum clamp.
            engine._head_pose_threshold_s = 1.5

            # ── Phase 4: Skip to segment 2 (starts at ~18s) ─────
            # Feed segments 2-4 (18s–56s) for maximum coverage.
            total_consumed = preroll_frames + frames_consumed
            seg2_start_frame = int(18 * fps)
            frames_to_skip = max(0, seg2_start_frame - total_consumed)
            for _ in range(frames_to_skip):
                cap.read()

            # ── Phase 5: Feed segments 2–4 (~38s of video) ───────
            feed_frames = int(38 * fps)
            for _ in range(feed_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                face_result = face_analyzer.process(frame)
                if face_result.face_detected and engine._is_head_deviated(
                    face_result, PresenceState.PRESENT
                ):
                    deviation_seen = True
                engine.update(face_result)
                fake_time[0] += frame_duration

            time_patcher.stop()

            # Sanity: the engine must have seen at least one deviated frame
            assert deviation_seen, (
                "No head-pose deviation detected in any frame. "
                "The video may not contain usable deviation data, or "
                "the baseline/tolerance values are wrong."
            )

            # ── Assert: at least one head-pose distraction fired ─
            pose_events = [e for e in events if e.event_type == EVENT_DISTRACTION_POSE]
            assert len(pose_events) >= 1, (
                f"Expected at least 1 Distraction_Pose event during "
                f"segments 2-4, but got {len(pose_events)}. "
                f"Total events: {len(events)}"
            )

        finally:
            face_analyzer.close()
            cap.release()
