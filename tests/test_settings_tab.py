# Tests for the Settings tab: adapter status lines and focus rules.
# ─────────────────────────────────────────────────────────────────
# Settings is where a user looks when the camera will not open, the
# computer sleeps mid-focus or window tracking does nothing, so each
# adapter's availability and reason must be on screen there.
# The device scan is stubbed so no real camera is probed, and the
# foreground adapter so no real window is read.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import pytest
from PySide6.QtWidgets import QLabel, QPushButton

from acuity.core.camera import CameraManager
from acuity.core.focus_rules import FocusRule, rules_from_data
from acuity.system import camera, foreground, power
from acuity.system.foreground import ForegroundInfo, ForegroundProvider
from acuity.ui.tabs import settings_tab
from acuity.ui.tabs.settings_tab import SettingsTab
from acuity.utils.config import ConfigManager


@pytest.fixture()
def no_device_scan(monkeypatch):
    monkeypatch.setattr(CameraManager, "list_devices", staticmethod(lambda: []))


@pytest.mark.parametrize(
    ("available", "status"),
    [(True, "Available"), (False, "Unavailable")],
)
def test_camera_group_shows_adapter_availability_and_reason(
    qtbot, monkeypatch, no_device_scan, available, status
):
    """A user whose camera will not open sees whether the backend is
    usable on this machine, and why, without reading the log."""
    reason = "Some explanation the adapter gave."
    monkeypatch.setattr(
        camera,
        "create_camera",
        lambda: camera.CameraAdapter(backend=0, available=available, reason=reason),
    )

    tab = SettingsTab()
    qtbot.addWidget(tab)

    label = tab.findChild(QLabel, "settingsCameraStatus")
    assert label is not None
    assert label.text().startswith(status)
    assert reason in label.text()


@pytest.mark.parametrize(
    ("available", "status"),
    [(True, "Available"), (False, "Unavailable")],
)
def test_power_group_shows_adapter_availability_and_reason(
    qtbot, monkeypatch, no_device_scan, available, status
):
    """A user whose computer sleeps during focus can see whether keeping
    it awake is supported on this OS, and why not."""
    reason = "Some explanation the adapter gave."
    monkeypatch.setattr(
        power,
        "create_power",
        lambda: power.PowerAdapter(available=available, reason=reason),
    )

    tab = SettingsTab()
    qtbot.addWidget(tab)

    label = tab.findChild(QLabel, "settingsPowerStatus")
    assert label is not None
    assert label.text().startswith(status)
    assert reason in label.text()


@pytest.mark.parametrize(
    ("available", "status"),
    [(True, "Available"), (False, "Unavailable")],
)
def test_focus_windows_group_shows_adapter_availability_and_reason(
    qtbot, monkeypatch, no_device_scan, available, status
):
    """A user whose window rules never fire can see whether window
    tracking works on this OS at all, and why not."""
    reason = "Some explanation the adapter gave."
    monkeypatch.setattr(
        foreground,
        "create_foreground",
        lambda: ForegroundProvider(available=available, reason=reason),
    )

    tab = SettingsTab()
    qtbot.addWidget(tab)

    label = tab.findChild(QLabel, "settingsForegroundStatus")
    assert label is not None
    assert label.text().startswith(status)
    assert reason in label.text()


class _Front(ForegroundProvider):
    def __init__(self, window: ForegroundInfo) -> None:
        super().__init__(available=True, reason="fake")
        self.window = window

    def current(self) -> ForegroundInfo | None:
        return self.window


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("app", FocusRule("app", "code.exe")),
        # The title is saved as a literal, though title rules are regexes.
        ("title", FocusRule("title", r"Overleaf \(draft\)")),
    ],
)
def test_capturing_the_current_window_saves_the_rule_the_tracker_reads(
    qtbot, monkeypatch, no_device_scan, kind, expected
):
    """The user clicks the capture button, switches to their work
    window, and saves it as an app or a title rule: that rule is then
    the one window tracking uses."""
    monkeypatch.setattr(
        foreground,
        "create_foreground",
        lambda: _Front(ForegroundInfo(app="code.exe", title="Overleaf (draft)")),
    )
    monkeypatch.setattr(settings_tab, "_CAPTURE_DELAY_S", 0.01)
    monkeypatch.setattr(SettingsTab, "_ask_rule_kind", lambda self, info: kind)

    tab = SettingsTab()
    qtbot.addWidget(tab)
    tab.findChild(QPushButton, "settingsFocusCaptureBtn").click()

    qtbot.waitUntil(
        lambda: rules_from_data(ConfigManager().get_json("focus_rules")) == [expected],
        timeout=2000,
    )


def test_unreadable_saved_rules_are_reported_where_the_user_edits_them(qtbot, no_device_scan):
    """Window tracking goes quiet when the saved rules cannot be read;
    Settings says so instead of showing an empty list as if none had
    ever been made."""
    ConfigManager().set_json("focus_rules", [{"kind": "title", "pattern": "("}])

    tab = SettingsTab()
    qtbot.addWidget(tab)

    error = tab.findChild(QLabel, "settingsFocusRuleError")
    assert not error.isHidden()
    assert "could not be read" in error.text()
