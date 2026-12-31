# Tests for presence fusion (face + pose detection -> PresenceState).
# ─────────────────────────────────────────────────────────────────
# Pure-logic unit tests on synthetic FaceResult / PoseResult; no models.
# ─────────────────────────────────────────────────────────────────
"""Tests for the presence fusion module."""

from __future__ import annotations

import pytest

from acuity.core.face_mesh import FaceResult
from acuity.core.pose_tracker import PoseResult
from acuity.core.presence import AbsenceConfirmation, PresenceState, determine_presence


def _face(detected: bool = True) -> FaceResult:
    return FaceResult(
        ear_left=0.3,
        ear_right=0.3,
        ear_avg=0.3,
        mar=0.0,
        pitch=0.0,
        yaw=0.0,
        roll=0.0,
        face_detected=detected,
    )


def _pose(detected: bool = True) -> PoseResult:
    return PoseResult(landmarks=None, pose_detected=detected)


class TestDeterminePresence:
    """Tests for the determine_presence() fusion function."""

    def test_both_detected_returns_present(self):
        """Face + pose → PRESENT."""
        assert determine_presence(_face(True), _pose(True)) == PresenceState.PRESENT

    def test_face_only_returns_present(self):
        """Face + no pose → PRESENT (face is sufficient)."""
        assert determine_presence(_face(True), _pose(False)) == PresenceState.PRESENT

    def test_pose_only_returns_present_no_face(self):
        """No face + pose → PRESENT_NO_FACE (user is there, looking away)."""
        assert determine_presence(_face(False), _pose(True)) == PresenceState.PRESENT_NO_FACE

    def test_neither_detected_returns_absent(self):
        """No face + no pose → ABSENT (user left)."""
        assert determine_presence(_face(False), _pose(False)) == PresenceState.ABSENT


# ── Absence confirmation ────────────────────────────────────────
#
# Each timeline is (frame time in seconds, presence), at irregular
# steps as a real capture loop delivers them; the expected column is
# what update() returns for that frame.  The 5 s comes from the spec:
# a block goes away only after 5 s of continuous absence.

_IN = PresenceState.PRESENT
_NO_FACE = PresenceState.PRESENT_NO_FACE
_OUT = PresenceState.ABSENT


def _feed(confirmation: AbsenceConfirmation, timeline):
    return [confirmation.update(presence, now) for now, presence in timeline]


class TestAbsenceConfirmation:
    """A block goes away only after 5 s of continuous absence, so one
    dropped frame (where face and body both went missing) never ends it."""

    def test_an_absence_under_5_s_is_never_confirmed(self):
        """A missing frame, or a few seconds out of view, is not leaving."""
        timeline = [(0.0, _OUT), (0.04, _OUT), (1.3, _OUT), (2.9, _OUT), (4.95, _OUT)]
        assert _feed(AbsenceConfirmation(), timeline) == [None] * 5

    def test_confirmed_once_at_5_s_with_the_time_it_began(self):
        """The away count starts at the first absent frame, so the caller
        is told when that was.  Later absent frames say nothing: one
        absence is one trip away."""
        timeline = [(10.0, _OUT), (12.7, _OUT), (15.2, _OUT), (15.3, _OUT), (40.0, _OUT)]
        assert _feed(AbsenceConfirmation(), timeline) == [None, None, 10.0, None, None]

    @pytest.mark.parametrize("back", [_IN, _NO_FACE], ids=["face seen", "person seen"])
    def test_presence_within_5_s_starts_the_count_again(self, back):
        """The 5 s must be continuous: a face, or a person seen without
        the face, coming back cancels the absence under way."""
        timeline = [(0.0, _OUT), (4.0, _OUT), (4.5, back), (4.6, _OUT), (9.0, _OUT), (9.7, _OUT)]
        assert _feed(AbsenceConfirmation(), timeline) == [None] * 5 + [4.6]

    def test_a_new_absence_after_a_return_is_confirmed_again(self):
        """Each trip away is its own absence."""
        timeline = [(0.0, _OUT), (5.0, _OUT), (6.0, _IN), (7.0, _OUT), (12.5, _OUT)]
        assert _feed(AbsenceConfirmation(), timeline) == [None, 0.0, None, None, 7.0]

    def test_reset_forgets_the_absence_under_way(self):
        """Frames that go unanalysed (a manual pause) tell nothing about
        the desk, so the count starts again from the next absent frame."""
        confirmation = AbsenceConfirmation()
        assert _feed(confirmation, [(0.0, _OUT), (4.0, _OUT)]) == [None, None]
        confirmation.reset()
        assert _feed(confirmation, [(30.0, _OUT), (34.9, _OUT), (35.1, _OUT)]) == [None, None, 30.0]

    def test_the_start_of_an_absence_under_way_is_known(self):
        """A camera lost partway through an absence still counts the away
        from that absence's first frame, so its start must be readable
        before the confirmation; with the user back there is none."""
        confirmation = AbsenceConfirmation()
        assert confirmation.absent_since is None
        _feed(confirmation, [(2.0, _OUT), (3.5, _OUT)])
        assert confirmation.absent_since == 2.0
        _feed(confirmation, [(3.6, _NO_FACE)])
        assert confirmation.absent_since is None
