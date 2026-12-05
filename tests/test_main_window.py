# Smoke test for the main window under PySide6.
# ─────────────────────────────────────────────────────────────────
# Builds the real MainWindow offscreen: every tab, widget, style sheet
# and signal connection it makes at start-up.  A PySide6 port break in
# the UI layer (a renamed enum, a Property, a signal signature) fails
# here instead of only at a manual launch.  Session behaviour is
# covered by test_session_e2e.py.  The sound player is stubbed (see
# conftest.silent_sound_player).  Whether the desktop has a tray is
# faked (tray.tray_supported), and QApplication.quit is recorded so a
# test never ends the shared QApplication.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication, QTabWidget

import acuity.db.database as database
from acuity.system import tray
from acuity.ui.main_window import MainWindow
from acuity.ui.styles.theme import apply_theme


@pytest.fixture()
def quit_calls(monkeypatch):
    """Records QApplication.quit() instead of ending the test run."""
    calls: list[None] = []
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: calls.append(None)))
    return calls


@pytest.fixture()
def make_window(qtbot, monkeypatch, silent_sound_player):
    """Builds a shown MainWindow on a desktop with or without a tray."""
    monkeypatch.setattr(database, "_instance", None)
    apply_theme(QApplication.instance(), mode="dark")

    def _make(*, tray_supported: bool) -> MainWindow:
        monkeypatch.setattr(tray, "tray_supported", lambda: tray_supported)
        w = MainWindow()
        qtbot.addWidget(w)
        w.show()
        return w

    yield _make
    database.get_db().close()


def test_window_opens_on_focus_with_insights_and_settings(make_window):
    """The user lands on Focus; Insights and Settings sit alongside."""
    window = make_window(tray_supported=True)
    tabs = window.centralWidget()
    assert isinstance(tabs, QTabWidget)
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Focus", "Insights", "Settings"]
    assert tabs.currentIndex() == 0


def test_closing_the_window_hides_it_to_the_tray(make_window, quit_calls):
    """Close (X) must not end a running session: the app lives in the tray."""
    window = make_window(tray_supported=True)
    window.close()
    assert not window.isVisible()
    assert quit_calls == []


def test_closing_the_window_quits_when_there_is_no_tray(make_window, quit_calls):
    """With no tray (GNOME by default), a hidden window could never be
    brought back, so close (X) quits the app instead."""
    window = make_window(tray_supported=False)
    window.close()
    assert not window.isVisible()
    assert quit_calls == [None]
