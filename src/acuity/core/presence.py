# Fuses face + pose detection into a unified presence signal.
# ─────────────────────────────────────────────────────────────────
# Resolves the ambiguity of ``face_detected=False`` by cross-
# referencing the PoseTracker's detection result.  MediaPipe
# FaceMesh loses tracking during large head movements (~41% of
# frames in testing), but PoseTracker (shoulders/torso) maintained
# 100% detection rate across all test scenarios.
#
# Tri-state presence signal:
#   PRESENT         — Face visible → normal tracking
#   PRESENT_NO_FACE — Face lost, body visible → user is looking away
#   ABSENT          — Neither visible → user may have left
#
# Absence confirmation: ABSENT frames alone never send a block away.
# AbsenceConfirmation confirms an absence only after ABSENCE_CONFIRM_S
# of them in a row, since one dropped frame used to end blocks; it takes
# the frame time as an argument, so its tests can step time unevenly.
#
# Thread: pure; called from the CV worker thread.
#
# Used by:
#   - cv_pipeline.py         (per-frame presence determination)
#   - fatigue_engine.py      (pauses blink tracker during no-face)
#
# Design rationale:
#   This module is intentionally a standalone pure-logic module with
#   zero ML dependencies.  Both cv_pipeline.py and fatigue_engine.py
#   read the fusion result; placing it here avoids circular imports
#   and keeps the rule in exactly one place.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

from enum import Enum, auto

from acuity.core.face_mesh import FaceResult
from acuity.core.pose_tracker import PoseResult
from acuity.utils.constants import ABSENCE_CONFIRM_S


class PresenceState(Enum):
    """Tri-state presence signal derived from face + pose detection.

    This enum represents the fused presence state of the user,
    combining face detection (MediaPipe FaceMesh) and body detection
    (MediaPipe Pose) into a single actionable signal.

    Members
    -------
    PRESENT
        Face is visible — all engines operate normally.
    PRESENT_NO_FACE
        Body (shoulders/torso) is visible but face is not — the
        user is physically present, the face turned away or out of
        frame.  The Away timer should NOT start.
    ABSENT
        Neither face nor body is visible — the user may have left.
        The absence confirmation should begin.
    """

    PRESENT = auto()
    PRESENT_NO_FACE = auto()
    ABSENT = auto()


def determine_presence(
    face: FaceResult,
    pose: PoseResult,
) -> PresenceState:
    """Determine user presence from face and pose detection results.

    Fuses the binary ``face_detected`` and ``pose_detected`` flags
    into a single tri-state signal.  The logic is intentionally
    simple and deterministic — no timers, no hysteresis, no state:

    - Face visible (regardless of pose) → ``PRESENT``
    - Face not visible + body visible → ``PRESENT_NO_FACE``
    - Neither visible → ``ABSENT``

    Parameters
    ----------
    face : FaceResult
        Output from :class:`~acuity.core.face_mesh.FaceMeshAnalyzer`.
    pose : PoseResult
        Output from :class:`~acuity.core.pose_tracker.PoseAnalyzer`.

    Returns
    -------
    PresenceState
        The fused presence state for this frame.

    Examples
    --------
    >>> from acuity.core.face_mesh import FaceResult
    >>> from acuity.core.pose_tracker import PoseResult
    >>> face = FaceResult(0.3, 0.3, 0.3, 0.0, 0.0, 0.0, True)
    >>> pose = PoseResult(None, True)
    >>> determine_presence(face, pose)
    <PresenceState.PRESENT: 1>
    """
    if face.face_detected:
        return PresenceState.PRESENT
    if pose.pose_detected:
        return PresenceState.PRESENT_NO_FACE
    return PresenceState.ABSENT


class AbsenceConfirmation:
    """Confirms an absence once it has lasted ``ABSENCE_CONFIRM_S``.

    Fed every analysed frame's presence with the time it was seen.  Any
    presence (the face, or a person without it) cancels the absence
    under way, so the seconds must be continuous.  Each absence is
    confirmed once.
    """

    def __init__(self) -> None:
        self._absent_since: float | None = None
        self._confirmed = False

    def update(self, presence: PresenceState, now: float) -> float | None:
        """Feed one frame.

        Returns the time of the absence's first absent frame on the
        frame that confirms it, and ``None`` on every other frame.
        """
        if presence != PresenceState.ABSENT:
            self.reset()
            return None
        if self._absent_since is None:
            self._absent_since = now
        if self._confirmed or now - self._absent_since < ABSENCE_CONFIRM_S:
            return None
        self._confirmed = True
        return self._absent_since

    @property
    def absent_since(self) -> float | None:
        """The first absent frame's time while an absence is under way."""
        return self._absent_since

    def reset(self) -> None:
        """Forget the absence under way, as frames stop being analysed."""
        self._absent_since = None
        self._confirmed = False
