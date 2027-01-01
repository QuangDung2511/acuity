# Settings control - Test alerts: fire each alert kind to see and hear it.
# ─────────────────────────────────────────────────────────────────
# Public API:
#   AlertTester(alert_manager, parent=None) -> QWidget
#
# One button per alert kind, in Settings → Alert Config.  Each fires a
# test alert (GLOSSARY) through AlertManager.fire_test, which toasts
# and sounds it in the user's current style and logs it as a test.
# The dialogs are this control's part, because core cannot open one:
# away opens the away dialog, and a fatigue alert or microsleep/sleep
# opens the rest prompt when a real one would (Fluid mode, unless the
# fatigue rest behaviour is Dynamic).  Their answer is thrown away.  The control holds
# no session and nothing here writes to the database, so a test alert
# works outside a session, cannot change one, and never reaches event
# review or Insights.
#
# A Log Only style shows and plays nothing, which looks broken, so the
# control names the Alert Config row that is set to Log Only.
#
# Thread: GUI.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from acuity.ui.widgets.away_dialog import AwayDialog
from acuity.ui.widgets.fatigue_rest_dialog import FatigueRestDialog
from acuity.utils.config import ConfigManager
from acuity.utils.constants import (
    ALERT_LOG_ONLY,
    FATIGUE_REST_DYNAMIC,
    FLUID_REST_DIVISOR,
    SESSION_MODE_FLUID,
    TEST_ALERT_AWAY,
    TEST_ALERT_DISTRACTION,
    TEST_ALERT_FATIGUE,
    TEST_ALERT_FATIGUE_WARNING,
    TEST_ALERT_MICROSLEEP,
)
from acuity.utils.logger import get_logger

if TYPE_CHECKING:
    from acuity.core.alert_manager import AlertManager

log = get_logger(__name__)

# (button label, kind), left to right: fatigue from mildest to worst,
# then distraction and away.
_ENTRIES: tuple[tuple[str, str], ...] = (
    ("Fatigue warning", TEST_ALERT_FATIGUE_WARNING),
    ("Fatigue alert", TEST_ALERT_FATIGUE),
    ("Microsleep / sleep", TEST_ALERT_MICROSLEEP),
    ("Window distraction", TEST_ALERT_DISTRACTION),
    ("Away", TEST_ALERT_AWAY),
)

# The Alert Config row (as the Settings tab labels it) whose style each
# kind alerts in.  Away has no style.
_STYLE_ROWS: dict[str, str] = {
    TEST_ALERT_FATIGUE_WARNING: "Fatigue Warning",
    TEST_ALERT_FATIGUE: "Fatigue Alert",
    TEST_ALERT_MICROSLEEP: "Fatigue Alert",
    TEST_ALERT_DISTRACTION: "Distractions",
}

# The kinds a real alert of which prompts a rest in Fluid mode: every
# Fatigue event does (SessionManager), the warning tier does not.
_REST_PROMPT_KINDS = (TEST_ALERT_FATIGUE, TEST_ALERT_MICROSLEEP)


class AlertTester(QWidget):
    """The Test alerts row: one button per alert kind, and a notice
    line for a kind whose style is Log Only.

    Parameters
    ----------
    alert_manager : AlertManager
        The app's alert manager; each button calls its ``fire_test``.
    parent : QWidget or None
        Qt parent.
    """

    def __init__(self, alert_manager: AlertManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._alert_mgr = alert_manager

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        row = QHBoxLayout()
        row.setSpacing(12)
        label = QLabel("Test alerts")
        label.setMinimumWidth(110)
        label.setProperty("secondary", True)
        row.addWidget(label)
        for text, kind in _ENTRIES:
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, k=kind: self._fire(k))
            row.addWidget(button)
        row.addStretch(1)
        root.addLayout(row)

        self._status = QLabel()
        self._status.setObjectName("alertTesterStatus")
        self._status.setProperty("secondary", True)
        self._status.setWordWrap(True)
        self._status.hide()
        root.addWidget(self._status)

    def _fire(self, kind: str) -> None:
        """Fire a test alert of *kind*, then open its dialog, if it has one."""
        style = self._alert_mgr.fire_test(kind)
        if style == ALERT_LOG_ONLY:
            self._status.setText(
                f"{_STYLE_ROWS[kind]} is set to Log Only, so this alert has no "
                "sound or notification. Choose another style above to see or hear it."
            )
            self._status.show()
        else:
            self._status.clear()
            self._status.hide()

        if kind == TEST_ALERT_AWAY:
            AwayDialog(parent=self).exec()
            log.info("Test alert: away dialog answered; nothing changes.")
        elif kind in _REST_PROMPT_KINDS and self._rest_prompt_on():
            FatigueRestDialog(self._sample_rest_s(), parent=self).exec()
            log.info("Test alert: rest prompt answered; nothing changes.")

    @staticmethod
    def _rest_prompt_on() -> bool:
        """Whether a real fatigue alert would prompt a rest now.

        It does in Fluid mode (SessionManager) unless the fatigue rest
        behaviour is Dynamic (MainWindow._on_fatigue_rest_prompt, whose
        test this repeats).  The session mode is saved when a session
        starts, so outside a session this follows the mode the last one
        ran in.
        """
        cfg = ConfigManager()
        return (
            cfg.get_str("session_mode") == SESSION_MODE_FLUID
            and cfg.get_str("fatigue_rest_behaviour") != FATIGUE_REST_DYNAMIC
        )

    @staticmethod
    def _sample_rest_s() -> float:
        """The rest the test rest prompt offers.

        The real prompt offers the block's focus time ÷
        FLUID_REST_DIVISOR.  A test has no block, so it offers what a
        block that reached the user's Fluid target would earn.
        """
        return ConfigManager().get_float("fluid_work_min") * 60 / FLUID_REST_DIVISOR
