# Foreground window adapter: which app and window title are in front.
# ─────────────────────────────────────────────────────────────────
# Responsibilities:
#   • create_foreground(): the provider for this OS, with an `available`
#     flag and a human-readable `reason` that Settings shows.
#   • ForegroundProvider.current(): the frontmost app and window title,
#     or None when there is no foreground window.
#
# Thread: GUI.  The window tracker polls current() from a timer on the
# GUI thread.
#
# Design:
#   • Window titles are private (a document name, a chat partner, a web
#     page).  They go to the caller only: this module never logs one, at
#     any level.
#   • Windows uses user32 and kernel32 through ctypes (stdlib).  `app`
#     is the lowercased executable basename (code.exe); Windows file
#     names ignore case, so rules need only one spelling.  When Windows
#     will not name the owning process (rare with the limited access
#     right; protected system processes, for one), app is "" and the
#     title is still returned.
#   • macOS (pyobjc) and Linux X11 (python-xlib) are stubs with
#     available=False for v1.  current() returns None, so the tracker
#     sees "no information" rather than a guess.
#   • Wayland lets no app read another app's window, so no backend can
#     be built for it; its reason says "not supported", not "not built".
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import ctypes
import ntpath
import os
import sys
from dataclasses import dataclass

from acuity.utils.logger import get_logger

log = get_logger(__name__)

# The library a full implementation would use, per sys.platform; named
# in the reason so Settings says what is missing.
_NOT_BUILT: dict[str, str] = {
    "darwin": "pyobjc",
    "linux": "python-xlib",
}

_WAYLAND_REASON = "window tracking is not supported on Wayland"

# OpenProcess access right, from WinNT.h.  The limited right is enough
# for QueryFullProcessImageNameW and is granted for more processes than
# PROCESS_QUERY_INFORMATION.
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
# Longest NT path in UTF-16 units, so a long-path install still fits.
_MAX_IMAGE_PATH = 32768


@dataclass(frozen=True)
class ForegroundInfo:
    """The frontmost window: its app's executable name and its title."""

    app: str
    title: str


class ForegroundProvider:
    """Answers which window is in front.

    This base class is the stub for an OS without an implementation:
    :meth:`current` always returns None.
    """

    def __init__(self, *, available: bool, reason: str) -> None:
        self.available = available
        self.reason = reason

    def current(self) -> ForegroundInfo | None:
        """Return the foreground window, or None if there is none."""
        return None


class _WindowsForeground(ForegroundProvider):
    """GetForegroundWindow and friends from user32 and kernel32."""

    def __init__(self, user32, kernel32) -> None:
        super().__init__(available=True, reason="Window tracking is on.")
        self._user32 = user32
        self._kernel32 = kernel32

    def current(self) -> ForegroundInfo | None:
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd:
            return None
        return ForegroundInfo(app=self._app_name(hwnd), title=self._title(hwnd))

    def _title(self, hwnd) -> str:
        # An empty title is a real answer (the desktop, some tool
        # windows), so it is returned as "" rather than treated as failure.
        length = self._user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        self._user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value

    def _app_name(self, hwnd) -> str:
        """Lowercased executable basename, or "" if Windows will not say."""
        pid = ctypes.c_uint32(0)
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            log.debug("Foreground: window has no owning process.")
            return ""
        handle = self._kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not handle:
            # Happens for some protected processes; logged with the PID
            # only, never the title.
            log.debug("Foreground: cannot open process %d.", pid.value)
            return ""
        try:
            buf = ctypes.create_unicode_buffer(_MAX_IMAGE_PATH)
            size = ctypes.c_uint32(_MAX_IMAGE_PATH)
            if not self._kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                log.debug("Foreground: cannot read image name of process %d.", pid.value)
                return ""
        finally:
            self._kernel32.CloseHandle(handle)
        # ntpath, not os.path: the image path is a Windows path whatever
        # OS the tests run on.
        return ntpath.basename(buf.value).lower()


def _prototype(fn, argtypes: list, restype) -> None:
    fn.argtypes = argtypes
    fn.restype = restype


def _on_wayland() -> bool:
    return bool(os.environ.get("WAYLAND_DISPLAY")) or (
        os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    )


def create_foreground() -> ForegroundProvider:
    """Choose the foreground provider for ``sys.platform``.

    Any OS without a working provider gets a stub that returns None,
    with a logged warning and a reason for Settings.
    """
    if sys.platform == "win32":
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # Explicit prototypes: without them ctypes passes and returns C
        # ints, which truncates 64-bit window and process handles.
        hwnd, handle, dword = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32
        _prototype(user32.GetForegroundWindow, [], hwnd)
        _prototype(user32.GetWindowTextLengthW, [hwnd], ctypes.c_int)
        _prototype(user32.GetWindowTextW, [hwnd, ctypes.c_wchar_p, ctypes.c_int], ctypes.c_int)
        _prototype(user32.GetWindowThreadProcessId, [hwnd, ctypes.POINTER(dword)], dword)
        _prototype(kernel32.OpenProcess, [dword, ctypes.c_int, dword], handle)
        _prototype(
            kernel32.QueryFullProcessImageNameW,
            [handle, dword, ctypes.c_wchar_p, ctypes.POINTER(dword)],
            ctypes.c_int,
        )
        _prototype(kernel32.CloseHandle, [handle], ctypes.c_int)
        return _WindowsForeground(user32, kernel32)

    if sys.platform.startswith("linux") and _on_wayland():
        reason = _WAYLAND_REASON
    else:
        lib = _NOT_BUILT.get(sys.platform)
        if lib is None:
            reason = f"Window tracking is not supported on {sys.platform}."
        else:
            reason = f"Window tracking ({lib}) is not built yet on {sys.platform}."
    log.warning(reason)
    return ForegroundProvider(available=False, reason=reason)
