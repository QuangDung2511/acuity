# Tests for the event review dialog: what it lists for the user to rate.
# ─────────────────────────────────────────────────────────────────
# Built off-screen and never exec()'d, so no modal blocks the run.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

from PySide6.QtWidgets import QLabel

from acuity.db.models import Event
from acuity.ui.widgets.event_review_dialog import EventReviewDialog
from acuity.utils.constants import EVENT_DISTRACTION_POSE


def test_a_past_head_pose_event_is_listed_with_its_reason(qtbot):
    """Head-pose distraction is gone (ADR 0005), but the events it raised
    stay in the database as history: one still reads as what it was,
    with its reason, rather than being dropped as an unknown type."""
    event = Event(
        event_id=7,
        session_id=1,
        block_id=1,
        timestamp="2015-09-09T10:06:00",
        event_type=EVENT_DISTRACTION_POSE,
        duration=20.0,
        reason="head_turn",
    )

    dialog = EventReviewDialog([event], "Session review.")
    qtbot.addWidget(dialog)

    assert "10:06:00   Distraction Pose (head_turn)" in [
        label.text() for label in dialog.findChildren(QLabel)
    ]
