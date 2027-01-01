# Tests for the foreground window adapter (create_foreground).
# ─────────────────────────────────────────────────────────────────
# The adapter tells the window tracker which app and window title are
# in front.  user32 and kernel32 are replaced by fakes that answer like
# the Win32 functions they stand in for, so the tests run on every OS
# and never read the real desktop.  Whether the real calls work is the
# by-hand check, run by the maintainer: current() names code.exe while
# VS Code is focused, and Calculator and Settings report their own
# executables (calculatorapp.exe, systemsettings.exe), not
# applicationframehost.exe.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import itertools
import logging
import sys

import pytest

from acuity.system import foreground


class _FakeDesktop:
    """Stands in for user32 and kernel32: one foreground window (or
    none), owned by one process, and that window's child windows.  Each
    fake answers the way its Win32 function does: 0/NULL on failure,
    text copied into the caller's buffer, out-parameters written through
    byref()."""

    def __init__(self, *, hwnd=0, title="", pid=0, image=None) -> None:
        self.hwnd, self.title, self.pid, self.image = hwnd, title, pid, image
        # The foreground window's child windows in z-order, as (hwnd,
        # owning pid).  A child may belong to another process, as the
        # app inside a Store app's frame does.
        self.children: list[tuple[int, int]] = []
        # Image paths of processes other than the foreground window's.
        self.other_images: dict[int, str] = {}
        self.image_query_fails = False
        self.open_handles: dict[int, int] = {}  # handle -> pid
        handles = itertools.count(70)
        desk = self

        def image_of(pid):
            return desk.image if pid == desk.pid else desk.other_images.get(pid)

        class _User32:
            def GetForegroundWindow():
                return desk.hwnd

            def GetWindowTextLengthW(hwnd):
                return len(desk.title) if hwnd == desk.hwnd else 0

            def GetWindowTextW(hwnd, buf, n):
                buf.value = desk.title[: n - 1]
                return len(buf.value)

            def GetWindowThreadProcessId(hwnd, pid_ref):
                owners = {desk.hwnd: desk.pid, **dict(desk.children)}
                pid_ref._obj.value = owners.get(hwnd, 0)
                return 1 if pid_ref._obj.value else 0

            def FindWindowExW(parent, after, cls, name):
                # Only the unfiltered walk over direct children is faked.
                assert cls is None and name is None
                kids = [child for child, _ in desk.children] if parent == desk.hwnd else []
                if not after:
                    return kids[0] if kids else 0
                i = kids.index(after) if after in kids else len(kids)
                return kids[i + 1] if i + 1 < len(kids) else 0

        class _Kernel32:
            def OpenProcess(access, inherit, pid):
                if image_of(pid) is None:
                    return 0
                handle = next(handles)
                desk.open_handles[handle] = pid
                return handle

            def QueryFullProcessImageNameW(handle, flags, buf, size_ref):
                if handle not in desk.open_handles or desk.image_query_fails:
                    return 0
                buf.value = image_of(desk.open_handles[handle])
                size_ref._obj.value = len(buf.value)
                return 1

            def CloseHandle(handle):
                desk.open_handles.pop(handle, None)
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
    assert desktop.open_handles == {}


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
    assert desktop.open_handles == {}


FRAME_HOST = r"C:\Windows\System32\ApplicationFrameHost.exe"
CALCULATOR = (
    r"C:\Program Files\WindowsApps"
    r"\Microsoft.WindowsCalculator_11.2405.2.0_x64__8wekyb3d8bbwe\CalculatorApp.exe"
)


def _store_frame(desktop, *, hosted_pid=None):
    """Put Calculator's frame in front, as Windows builds it: a frame
    owned by applicationframehost.exe holding the host's own title-bar
    child and, unless the app is suspended, the app's window."""
    desktop.hwnd, desktop.title, desktop.pid, desktop.image = 0x5000, "Calculator", 900, FRAME_HOST
    desktop.children = [(0x5001, 900)]
    if hosted_pid is not None:
        desktop.children.append((0x5002, hosted_pid))


def test_store_app_is_named_by_the_app_it_hosts(desktop):
    """Windows hosts Calculator, Settings and Photos in frames owned by
    applicationframehost.exe.  Named by that host, one rule for one Store
    app would cover them all, so the app is the process that owns the
    window inside the frame.  Every process handle opened is closed."""
    _store_frame(desktop, hosted_pid=5150)
    desktop.other_images[5150] = CALCULATOR
    provider = foreground.create_foreground()

    info = provider.current()

    assert info == foreground.ForegroundInfo(app="calculatorapp.exe", title="Calculator")
    assert desktop.open_handles == {}


@pytest.mark.parametrize(
    "hosted_pid",
    [
        pytest.param(None, id="suspended: no app window in the frame"),
        pytest.param(5150, id="app process cannot be opened"),
    ],
)
def test_store_app_falls_back_to_the_host_when_windows_will_not_say(desktop, hosted_pid):
    """While a Store app is suspended its window leaves the frame, and
    Windows refuses to open some processes.  Then the host's name is the
    best answer: a rule on applicationframehost.exe keeps working, and an
    empty app would lose the window to app rules altogether."""
    _store_frame(desktop, hosted_pid=hosted_pid)  # 5150's image stays unknown
    provider = foreground.create_foreground()

    info = provider.current()

    assert info == foreground.ForegroundInfo(app="applicationframehost.exe", title="Calculator")
    assert desktop.open_handles == {}


OUTLOOK = (
    r"C:\Program Files\WindowsApps"
    r"\Microsoft.OutlookForWindows_1.0_x64__8wekyb3d8bbwe\olk.exe"
)
WEBVIEW = r"C:\Program Files (x86)\Microsoft\EdgeWebView\msedgewebview2.exe"


def test_ordinary_app_keeps_its_name_beside_another_process_window(desktop):
    """Ordinary apps embed windows of other processes too: new Outlook
    draws its panes in msedgewebview2.exe child windows.  Only a Store
    app's frame is named by its child, or every WebView2 app would
    collapse into one "msedgewebview2.exe"."""
    desktop.hwnd, desktop.title, desktop.pid, desktop.image = 0x6000, "Outlook", 700, OUTLOOK
    desktop.children = [(0x6001, 7100)]
    desktop.other_images[7100] = WEBVIEW
    provider = foreground.create_foreground()

    assert provider.current() == foreground.ForegroundInfo(app="olk.exe", title="Outlook")


def test_window_title_never_reaches_the_log(desktop, caplog):
    """Titles name documents, chats and web pages.  They are handed to
    the caller only, never logged, even at DEBUG and even when a call
    fails part-way, or a Store app falls back to its host."""
    desktop.hwnd, desktop.title, desktop.pid = 0x1234, TITLE, 4242
    provider = foreground.create_foreground()

    with caplog.at_level(logging.DEBUG):
        provider.current()  # image lookup fails: desktop.image is None
        desktop.image = VS_CODE
        provider.current()
        _store_frame(desktop, hosted_pid=5150)  # 5150 cannot be opened
        desktop.title = TITLE
        provider.current()
        desktop.other_images[5150] = CALCULATOR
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
