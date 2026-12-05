# Tray adapter: whether this desktop has a system tray to hide into.
# ─────────────────────────────────────────────────────────────────
# Responsibilities:
#   • tray_supported(): true when the main window can hide to a tray
#     icon the user can reach.  When false, closing the window quits
#     the app (MainWindow.closeEvent).
#
# Thread: GUI.  Qt's tray probe needs the QApplication.
#
# Design:
#   • Windows always has a notification area, so it answers true
#     without asking Qt.  This keeps Windows behaviour as it was, also
#     where Qt's probe says no (the offscreen test platform).
#   • Every other OS asks QSystemTrayIcon.isSystemTrayAvailable().
#     GNOME has no tray by default; hiding there would leave the app
#     running with no window and no icon to bring it back.  On macOS
#     Qt is expected to report true (the menu bar holds the icon);
#     untested here.
#   • Unlike power, foreground and camera there is no create_*()
#     factory and no available/reason pair: the answer is one bool,
#     no OS-specific module is imported, and a missing tray is not a
#     fault for Settings to explain.  MainWindow logs it instead.
#   • The main window asks once, when it is built: a tray that appears
#     or goes away later does not change what closing the window does.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import sys

from PySide6.QtWidgets import QSystemTrayIcon


def tray_supported() -> bool:
    """Whether the main window may hide to the system tray on close."""
    if sys.platform == "win32":
        return True
    return QSystemTrayIcon.isSystemTrayAvailable()
