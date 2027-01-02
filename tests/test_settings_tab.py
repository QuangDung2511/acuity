# Tests for the Settings tab: adapter status, focus rules, removed settings.
# ─────────────────────────────────────────────────────────────────
# Settings is where a user looks when the camera will not open, the
# computer sleeps mid-focus or window tracking does nothing, so each
# adapter's availability and reason must be on screen there.
# The device scan is stubbed so no real camera is probed, and the
# foreground adapter so no real window is read.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
)

from acuity.core.camera import CameraManager
from acuity.core.focus_rules import Rule, rules_from_data
from acuity.system import camera, foreground, power
from acuity.system.foreground import ForegroundInfo, ForegroundProvider
from acuity.ui.tabs import settings_tab
from acuity.ui.tabs.settings_tab import SettingsTab
from acuity.utils.config import ConfigManager
from acuity.utils.constants import APP_NAME, APP_ORG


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

    tab = SettingsTab(MagicMock())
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

    tab = SettingsTab(MagicMock())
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

    tab = SettingsTab(MagicMock())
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
    ("window", "kind", "chosen_list", "saved_to", "expected"),
    [
        (
            ForegroundInfo(app="code.exe", title="main.py - Visual Studio Code"),
            "app",
            "Focus",
            "focus_rules",
            Rule("app", "code.exe"),
        ),
        # A browser is captured by its site's name, saved to match literally.
        (
            ForegroundInfo(
                app="chrome.exe", title="(3) lofi beats - YouTube (Live) - Google Chrome"
            ),
            "site",
            "Distraction",
            "distraction_rules",
            Rule("site", r"YouTube \(Live\)"),
        ),
    ],
)
def test_capturing_the_current_window_saves_the_rule_the_tracker_reads(
    qtbot, monkeypatch, no_device_scan, window, kind, chosen_list, saved_to, expected
):
    """The user chooses a list, clicks the capture button, switches to
    the window, and saves its app or, for a browser, its website: that
    rule is then the one window tracking uses, on the list chosen."""
    monkeypatch.setattr(foreground, "create_foreground", lambda: _Front(window))
    monkeypatch.setattr(settings_tab, "_CAPTURE_DELAY_S", 0.01)
    monkeypatch.setattr(SettingsTab, "_ask_rule_kind", lambda self, info: kind)

    tab = SettingsTab(MagicMock())
    qtbot.addWidget(tab)
    tab.findChild(QComboBox, "settingsRuleListCombo").setCurrentText(chosen_list)
    tab.findChild(QPushButton, "settingsRuleCaptureBtn").click()

    qtbot.waitUntil(lambda: _saved(saved_to) == [expected], timeout=2000)


def _saved(name: str) -> list[Rule]:
    return rules_from_data(ConfigManager().get_json(name))


def _add_rule(qtbot, tab: SettingsTab, chosen_list: str, kind: str, text: str) -> None:
    """Fill in the rule editor the way the user does, then click Add."""
    tab.findChild(QComboBox, "settingsRuleListCombo").setCurrentText(chosen_list)
    tab.findChild(QComboBox, "settingsRuleKindCombo").setCurrentText(kind)
    qtbot.keyClicks(tab.findChild(QLineEdit, "settingsRulePatternEdit"), text)
    tab.findChild(QPushButton, "settingsRuleAddBtn").click()


def test_a_rule_added_as_a_distraction_goes_on_the_distraction_list(qtbot, no_device_scan):
    """Until the picker replaces it, this editor is where the user says
    "Steam is a distraction": the rule must land on the distraction list,
    not turn Steam into focus work."""
    tab = SettingsTab(MagicMock())
    qtbot.addWidget(tab)

    _add_rule(qtbot, tab, "Distraction", "App", "steam.exe")

    assert _saved("distraction_rules") == [Rule("app", "steam.exe")]
    assert _saved("focus_rules") == []


def test_typed_website_text_is_saved_to_match_literally(qtbot, no_device_scan):
    """The user types what the tab shows; the dot in "cppreference.com"
    must match only a dot, not any character."""
    tab = SettingsTab(MagicMock())
    qtbot.addWidget(tab)

    _add_rule(qtbot, tab, "Focus", "Website", "cppreference.com")

    assert _saved("focus_rules") == [Rule("site", r"cppreference\.com")]


def _shown_rules(tab: SettingsTab) -> list[str]:
    shown = tab.findChild(QListWidget, "settingsRuleList")
    return [shown.item(row).text() for row in range(shown.count())]


def test_both_lists_are_shown_with_site_rules_as_websites(qtbot, no_device_scan):
    """Every rule is in one place, marked with its list.  A v0.1 title
    rule shows as a website, since browser windows are all it matches now."""
    cfg = ConfigManager()
    cfg.set_json(
        "focus_rules",
        [{"kind": "app", "pattern": "code.exe"}, {"kind": "title", "pattern": "overleaf"}],
    )
    cfg.set_json("distraction_rules", [{"kind": "app", "pattern": "steam.exe"}])

    tab = SettingsTab(MagicMock())
    qtbot.addWidget(tab)

    assert _shown_rules(tab) == [
        "Focus · App: code.exe",
        "Focus · Website: overleaf",
        "Distraction · App: steam.exe",
    ]


def test_removing_a_distraction_rule_leaves_the_focus_rules_alone(qtbot, no_device_scan):
    """Removing the rule the user selected must not take another list's
    rule with it."""
    cfg = ConfigManager()
    cfg.set_json("focus_rules", [{"kind": "app", "pattern": "code.exe"}])
    cfg.set_json("distraction_rules", [{"kind": "app", "pattern": "steam.exe"}])
    tab = SettingsTab(MagicMock())
    qtbot.addWidget(tab)

    tab.findChild(QListWidget, "settingsRuleList").setCurrentRow(1)
    tab.findChild(QPushButton, "settingsRuleRemoveBtn").click()

    assert _saved("distraction_rules") == []
    assert _saved("focus_rules") == [Rule("app", "code.exe")]
    assert _shown_rules(tab) == ["Focus · App: code.exe"]


def test_the_sleepiness_rating_is_off_until_the_user_turns_it_on(qtbot, no_device_scan):
    """The rating is one more prompt at every rest, so nobody gets it
    unasked; ticking the box is what makes the rests ask."""
    tab = SettingsTab(MagicMock())
    qtbot.addWidget(tab)
    box = next(
        b for b in tab.findChildren(QCheckBox) if b.text() == "Ask me how sleepy I was at each rest"
    )
    assert not box.isChecked()
    assert ConfigManager().get_bool("ask_sleepiness_rating") is False

    box.click()

    assert ConfigManager().get_bool("ask_sleepiness_rating") is True


def test_head_pose_settings_are_gone_and_old_values_are_ignored(qtbot, no_device_scan, caplog):
    """Head-pose distraction is gone (ADR 0005), so Settings must not
    offer its threshold or Desk Writing Mode: controls that do nothing.
    A settings file saved by v0.1 still holds both values; Settings
    opens over it without a warning.  The adapters' own warnings (on an
    OS they don't support yet) are not about settings, so they are
    left out."""
    v01_file = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, APP_ORG, APP_NAME)
    v01_file.setValue("thresholds/head_pose_s", 45)
    v01_file.setValue("features/desk_writing_mode", True)
    v01_file.sync()

    with caplog.at_level(logging.WARNING):
        tab = SettingsTab(MagicMock())
    qtbot.addWidget(tab)

    shown = [w.text().lower() for w in tab.findChildren(QAbstractButton)]
    shown += [w.text().lower() for w in tab.findChildren(QLabel)]
    assert not [t for t in shown if "head pose" in t or "desk writing" in t]
    assert [r for r in caplog.records if not r.name.startswith("acuity.system")] == []


def test_a_broken_list_stays_reported_while_the_other_list_is_edited(qtbot, no_device_scan):
    """Adding a focus rule rewrites only the focus list: the distraction
    list is still unreadable, so Settings must keep saying so."""
    ConfigManager().set_json("distraction_rules", [{"kind": "site", "pattern": "("}])
    tab = SettingsTab(MagicMock())
    qtbot.addWidget(tab)

    _add_rule(qtbot, tab, "Focus", "App", "code.exe")

    error = tab.findChild(QLabel, "settingsRuleError")
    assert not error.isHidden()
    assert "distraction rules could not be read" in error.text()


@pytest.mark.parametrize("name", ["focus_rules", "distraction_rules"])
def test_unreadable_saved_rules_are_reported_where_the_user_edits_them(qtbot, no_device_scan, name):
    """Window tracking goes quiet when the saved rules cannot be read;
    Settings says so instead of showing an empty list as if none had
    ever been made."""
    ConfigManager().set_json(name, [{"kind": "site", "pattern": "("}])

    tab = SettingsTab(MagicMock())
    qtbot.addWidget(tab)

    error = tab.findChild(QLabel, "settingsRuleError")
    assert not error.isHidden()
    assert "could not be read" in error.text()
