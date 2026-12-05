# Tests for the tray adapter (tray_supported).
# ─────────────────────────────────────────────────────────────────
# Whether this desktop has a system tray decides what closing the
# window does (see test_main_window.py).  sys.platform and Qt's tray
# probe are faked, so every case runs on every OS.  Whether a real
# GNOME session reports no tray is the by-hand check.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import sys

import pytest
from PySide6.QtWidgets import QSystemTrayIcon

from acuity.system import tray


def _fake_qt_tray(monkeypatch, available: bool) -> None:
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: available))


def test_windows_always_has_a_tray(monkeypatch):
    """Windows always has a notification area, so its behaviour stays as
    it was even where Qt's probe says no (offscreen tests, a session
    whose taskbar has not started yet)."""
    monkeypatch.setattr(sys, "platform", "win32")
    _fake_qt_tray(monkeypatch, available=False)

    assert tray.tray_supported() is True


@pytest.mark.parametrize("available", [True, False])
def test_linux_asks_qt_whether_a_tray_exists(monkeypatch, available):
    """GNOME has no tray by default while KDE and most others do, so on
    Linux the answer comes from the running desktop."""
    monkeypatch.setattr(sys, "platform", "linux")
    _fake_qt_tray(monkeypatch, available=available)

    assert tray.tray_supported() is available
