# Tests for the foreground window adapter (create_foreground).
# ─────────────────────────────────────────────────────────────────
# The adapter tells the window tracker which app and window title are
# in front.  user32 and kernel32 are replaced by fakes that answer like
# the Win32 functions they stand in for, so the tests run on every OS
# and never read the real desktop.  Whether the real calls work is the
# by-hand check: current() names code.exe while VS Code is focused.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import logging
import sys

import pytest

from acuity.system import foreground


class _FakeDesktop:
    """Stands in for user32 and kernel32: one foreground window (or
    none), owned by one process.  Each fake answers the way its Win32
    function does: 0/NULL on failure, text copied into the caller's
    buffer, out-parameters written through byref()."""

    def __init__(self, *, hwnd=0, title="", pid=0, image=None) -> None:
        self.hwnd, self.title, self.pid, self.image = hwnd, title, pid, image
        self.image_query_fails = False
        self.open_handles: set[int] = set()
        desk = self

        class _User32:
            def GetForegroundWindow():
                return desk.hwnd

            def GetWindowTextLengthW(hwnd):
                return len(desk.title) if hwnd == desk.hwnd else 0

            def GetWindowTextW(hwnd, buf, n):
                buf.value = desk.title[: n - 1]
                return len(buf.value)

            def GetWindowThreadProcessId(hwnd, pid_ref):
                pid_ref._obj.value = desk.pid
                return 1 if desk.pid else 0

        class _Kernel32:
            def OpenProcess(access, inherit, pid):
                if desk.image is None or pid != desk.pid:
                    return 0
                desk.open_handles.add(77)
                return 77

            def QueryFullProcessImageNameW(handle, flags, buf, size_ref):
                if handle not in desk.open_handles or desk.image_query_fails:
                    return 0
                buf.value = desk.image
                size_ref._obj.value = len(desk.image)
                return 1

            def CloseHandle(handle):
                desk.open_handles.discard(handle)
                return 1

        self.dlls = {"user32": _User32, "kernel32": _Kernel32}


@pytest.fixture()
def desktop(monkeypatch):
    """Make create_foreground() see Windows, backed by a fake desktop."""
    desk = _FakeDesktop()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        foreground.ctypes,
        "WinDLL",
        lambda name, *a, **k: desk.dlls[name],
        raising=False,
    )
    return desk


def test_no_foreground_window_gives_none(desktop):
    """With the screen locked or nothing focused, Windows reports no
    foreground window.  The tracker must get None, not an empty app it
    could mistake for a real one."""
    provider = foreground.create_foreground()

    assert provider.available
    assert provider.current() is None


VS_CODE = r"C:\Users\someone\AppData\Local\Programs\Microsoft VS Code\Code.exe"
TITLE = "secret-plan.md - acuity - Visual Studio Code"


def test_focused_window_gives_executable_name_and_title(desktop):
    """The tracker matches rules on the executable name, so app is the
    basename of the process image, lowercased (Windows file names ignore
    case, so Code.exe and code.exe are one app).  The process handle is
    closed again: the tracker polls every second, and a leak would grow
    for the whole session."""
    desktop.hwnd, desktop.title, desktop.pid, desktop.image = 0x1234, TITLE, 4242, VS_CODE
    provider = foreground.create_foreground()

    info = provider.current()

    assert info == foreground.ForegroundInfo(app="code.exe", title=TITLE)
    assert desktop.open_handles == set()


def test_process_name_unreadable_still_gives_title(desktop):
    """Windows refuses to open some processes (an elevated app, a
    protected service).  The title is still useful to title rules, so
    the window is reported with an empty app rather than dropped."""
    desktop.hwnd, desktop.title, desktop.pid = 0x1234, TITLE, 4242
    provider = foreground.create_foreground()

    assert provider.current() == foreground.ForegroundInfo(app="", title=TITLE)


def test_process_handle_closed_when_image_name_unreadable(desktop):
    """If the process opens but its image name cannot be read, the
    handle must still be closed: at one poll a second, a handle leaked
    on this path would grow for the whole session."""
    desktop.hwnd, desktop.title, desktop.pid, desktop.image = 0x1234, TITLE, 4242, VS_CODE
    desktop.image_query_fails = True
    provider = foreground.create_foreground()

    assert provider.current() == foreground.ForegroundInfo(app="", title=TITLE)
    assert desktop.open_handles == set()


def test_window_title_never_reaches_the_log(desktop, caplog):
    """Titles name documents, chats and web pages.  They are handed to
    the caller only, never logged, even at DEBUG and even when a call
    fails part-way."""
    desktop.hwnd, desktop.title, desktop.pid = 0x1234, TITLE, 4242
    provider = foreground.create_foreground()

    with caplog.at_level(logging.DEBUG):
        provider.current()  # image lookup fails: desktop.image is None
        desktop.image = VS_CODE
        provider.current()

    assert "secret-plan" not in caplog.text


@pytest.mark.parametrize("platform", ["darwin", "linux", "freebsd"])
def test_other_platforms_report_unavailable_and_return_nothing(monkeypatch, platform):
    """Only Windows is built for v1.  Elsewhere Settings must say window
    tracking is off, and the tracker gets None rather than a guess."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)

    provider = foreground.create_foreground()

    assert not provider.available
    assert "window" in provider.reason.lower()
    assert provider.current() is None


@pytest.mark.parametrize(
    ("var", "value"), [("XDG_SESSION_TYPE", "wayland"), ("WAYLAND_DISPLAY", "wayland-0")]
)
def test_wayland_says_it_is_unsupported(monkeypatch, var, value):
    """Wayland gives no app a way to read another app's window, so no
    later backend can fix it.  The expected reason is the spec's wording,
    which says "not supported" rather than "not built"."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
    monkeypatch.setenv(var, value)

    provider = foreground.create_foreground()

    assert not provider.available
    assert provider.reason == "window tracking is not supported on Wayland"
