# Tests for the sleepiness rating prompt: the scale it shows and its one click.
# ─────────────────────────────────────────────────────────────────
# Built off-screen and never exec()'d, so no modal blocks the run.
# The anchors expected here are the Karolinska Sleepiness Scale's
# verbal anchors, written out from the scale, not read back from the
# dialog's own table.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QPushButton

from acuity.ui.widgets.sleepiness_rating_dialog import SleepinessRatingDialog

_KSS = [
    "1  Extremely alert",
    "2  Very alert",
    "3  Alert",
    "4  Rather alert",
    "5  Neither alert nor sleepy",
    "6  Some signs of sleepiness",
    "7  Sleepy but no effort to keep awake",
    "8  Sleepy, some effort to keep awake",
    "9  Extremely sleepy, fighting sleep",
]


def _buttons(dialog: SleepinessRatingDialog) -> list[str]:
    return [b.text() for b in dialog.findChildren(QPushButton)]


def test_the_prompt_offers_all_nine_points_with_their_anchors(qtbot):
    """A rating is only comparable with other KSS data if the user sees
    the scale's own words for every point, the even ones included, in
    order from alert to sleepy."""
    dialog = SleepinessRatingDialog()
    qtbot.addWidget(dialog)

    assert [t for t in _buttons(dialog) if t[0].isdigit()] == _KSS


def _button(dialog: SleepinessRatingDialog, text: str) -> QPushButton:
    return next(b for b in dialog.findChildren(QPushButton) if b.text() == text)


def test_one_click_on_a_point_answers_with_it(qtbot):
    """The rating must never get in the way of the rest: clicking a point
    is the whole answer, with no separate Save to press."""
    dialog = SleepinessRatingDialog()
    qtbot.addWidget(dialog)

    qtbot.mouseClick(_button(dialog, "7  Sleepy but no effort to keep awake"), Qt.LeftButton)

    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.rating() == 7


def test_skip_answers_nothing(qtbot):
    """A user who would rather not say can skip; no point is recorded
    for them, rather than a guess."""
    dialog = SleepinessRatingDialog()
    qtbot.addWidget(dialog)

    qtbot.mouseClick(_button(dialog, "Skip"), Qt.LeftButton)

    assert dialog.result() == QDialog.DialogCode.Rejected
    assert dialog.rating() is None


@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Escape])
def test_a_key_press_skips_rather_than_answers(qtbot, key):
    """The prompt opens while the user may still be typing: an Enter
    meant for their work must not answer for them, and Escape is the
    keyboard's Skip."""
    dialog = SleepinessRatingDialog()
    qtbot.addWidget(dialog)
    dialog.show()

    qtbot.keyClick(dialog, key)

    assert dialog.result() == QDialog.DialogCode.Rejected
    assert dialog.rating() is None
