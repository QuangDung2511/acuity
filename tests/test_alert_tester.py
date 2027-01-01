# Tests for the Test alerts control in Settings → Alert Config.
# ─────────────────────────────────────────────────────────────────
# A new user fires each alert here to see and hear it.  The alert
# manager is stubbed: it records each test alert and answers with the
# style the test sets, since its sound and toast are covered in
# test_alert_manager.py (outside the suite: QtMultimedia can hang).
# The away dialog and the rest prompt are stood in for, since a real
# modal would block.  No session exists in these tests, which is the
# point: test alerts work outside one.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QPushButton

from acuity.ui.widgets import alert_tester
from acuity.ui.widgets.alert_tester import AlertTester
from acuity.utils.config import ConfigManager
from acuity.utils.constants import (
    ALERT_LOG_ONLY,
    ALERT_NOTIFICATION_AND_SOUND,
    FATIGUE_REST_DYNAMIC,
    FATIGUE_REST_PROMPT,
    SESSION_MODE_FLUID,
    SESSION_MODE_STRUCTURED,
    TEST_ALERT_AWAY,
    TEST_ALERT_DISTRACTION,
    TEST_ALERT_FATIGUE,
    TEST_ALERT_FATIGUE_WARNING,
    TEST_ALERT_MICROSLEEP,
)

# The five entries, one per alert kind, left to right, with the kind each fires.
_ENTRIES = [
    ("Fatigue warning", TEST_ALERT_FATIGUE_WARNING),
    ("Fatigue alert", TEST_ALERT_FATIGUE),
    ("Microsleep / sleep", TEST_ALERT_MICROSLEEP),
    ("Window distraction", TEST_ALERT_DISTRACTION),
    ("Away", TEST_ALERT_AWAY),
]


class _StubAlerts:
    """Stands in for AlertManager: records each test alert fired and
    answers with the style the test sets (away has none)."""

    def __init__(self) -> None:
        self.fired: list[str] = []
        self.style = ALERT_NOTIFICATION_AND_SOUND

    def fire_test(self, kind: str) -> str | None:
        self.fired.append(kind)
        return None if kind == TEST_ALERT_AWAY else self.style


@pytest.fixture()
def opened(monkeypatch):
    """The away dialog and the rest prompt, stood in for, logging into
    one list as they open.  Each gives the answer that would change a
    real session: End Session, and Take Rest."""
    opened: list[str] = []

    class Away:
        def __init__(self, parent=None) -> None:
            opened.append("away dialog")

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Rejected

    class RestPrompt:
        def __init__(self, rest_duration_s, parent=None) -> None:
            opened.append("rest prompt")

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(alert_tester, "AwayDialog", Away)
    monkeypatch.setattr(alert_tester, "FatigueRestDialog", RestPrompt)
    return opened


@pytest.fixture()
def tester(qtbot, opened):
    """An AlertTester on a stubbed alert manager.  Yields (tester, alerts)."""
    alerts = _StubAlerts()
    widget = AlertTester(alerts)
    qtbot.addWidget(widget)
    return widget, alerts


def _click(qtbot, widget: AlertTester, label: str) -> None:
    (button,) = [b for b in widget.findChildren(QPushButton) if b.text() == label]
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)


def test_there_is_one_entry_per_alert_kind_and_each_fires_its_own(qtbot, tester):
    """A new user can see and hear every alert Acuity raises, each from
    its own entry, through the alert manager (with no session running)."""
    widget, alerts = tester

    assert [b.text() for b in widget.findChildren(QPushButton)] == [e[0] for e in _ENTRIES]
    for label, _ in _ENTRIES:
        _click(qtbot, widget, label)

    assert alerts.fired == [kind for _, kind in _ENTRIES]


@pytest.mark.parametrize(
    ("label", "row"),
    [
        ("Fatigue warning", "Fatigue Warning"),
        ("Fatigue alert", "Fatigue Alert"),
        ("Microsleep / sleep", "Fatigue Alert"),
        ("Window distraction", "Distractions"),
    ],
)
def test_a_log_only_alert_says_so_instead_of_doing_nothing(qtbot, tester, label, row):
    """A test that shows and plays nothing looks broken.  Told which
    Alert Config row is on Log Only (a microsleep alerts in the Fatigue
    Alert style), the user knows what to change; once that row has a
    style that shows something, the notice goes."""
    widget, alerts = tester
    status = widget.findChild(QLabel, "alertTesterStatus")

    alerts.style = ALERT_LOG_ONLY
    _click(qtbot, widget, label)
    assert f"{row} is set to Log Only" in status.text()

    alerts.style = ALERT_NOTIFICATION_AND_SOUND
    _click(qtbot, widget, label)
    assert "Log Only" not in status.text()


def test_the_away_test_opens_the_away_dialog(qtbot, tester, opened):
    """Away alerts with its dialog alone, so that is what its test shows."""
    widget, _ = tester

    _click(qtbot, widget, "Away")

    assert opened == ["away dialog"]


@pytest.mark.parametrize(
    ("mode", "behaviour", "prompts"),
    [
        (SESSION_MODE_FLUID, FATIGUE_REST_PROMPT, ["Fatigue alert", "Microsleep / sleep"]),
        (SESSION_MODE_FLUID, FATIGUE_REST_DYNAMIC, []),
        (SESSION_MODE_STRUCTURED, FATIGUE_REST_PROMPT, []),
    ],
)
def test_fatigue_tests_show_the_rest_prompt_when_a_real_fatigue_alert_would(
    qtbot, tester, opened, mode, behaviour, prompts
):
    """In Fluid mode with the Prompt behaviour, a fatigue alert (alert
    tier, microsleep or sleep) asks whether to rest, so those two tests
    ask too.  The warning tier and distractions never prompt a rest."""
    widget, _ = tester
    ConfigManager().set("session_mode", mode)
    ConfigManager().set("fatigue_rest_behaviour", behaviour)

    prompted_by = []
    for label in ("Fatigue warning", "Fatigue alert", "Microsleep / sleep", "Window distraction"):
        _click(qtbot, widget, label)
        if opened:
            prompted_by.append(label)
            opened.clear()

    assert prompted_by == prompts
