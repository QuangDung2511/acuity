# Power adapter: keeps the computer awake during a focus block.
# ─────────────────────────────────────────────────────────────────
# Responsibilities:
#   • create_power(): the adapter for this OS, with an `available` flag
#     and a human-readable `reason` that Settings shows.
#   • inhibit_sleep(): stop the system sleeping and the display
#     blanking.  release(): return to the OS's normal rules.
#
# Thread: GUI.  The session manager calls both methods on the GUI
# thread.  On Windows this matters: SetThreadExecutionState sets the
# state of the calling thread, so release() must run on the thread
# that called inhibit_sleep().
#
# Design:
#   • Windows uses SetThreadExecutionState through ctypes (stdlib).
#     ES_CONTINUOUS makes one call hold until the next, so no keep-alive
#     timer is needed, and Windows drops the request when the process
#     exits, so a crash cannot leave the computer stuck awake.
#   • The display flag is part of the inhibit: a blanked screen hides
#     the timer, and some laptops suspend the webcam with it.
#   • macOS (caffeinate -i -w <pid>) and Linux (systemd-inhibit or the
#     D-Bus ScreenSaver inhibit) are stubs with available=False for v1;
#     they do nothing, and the session runs as before.
#   • The session manager decides when to inhibit and keeps it to one
#     inhibit per hold; this module does not count calls.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import ctypes
import sys

from acuity.utils.logger import get_logger

log = get_logger(__name__)

# SetThreadExecutionState flags, from WinBase.h.
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002

_INHIBIT_FLAGS = _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED
_RELEASE_FLAGS = _ES_CONTINUOUS  # ES_CONTINUOUS alone clears the other flags

# The tool a full implementation would use, per sys.platform; named in
# the reason so Settings says what is missing.
_NOT_BUILT: dict[str, str] = {
    "darwin": "caffeinate",
    "linux": "systemd-inhibit or the D-Bus screensaver inhibit",
}


class PowerAdapter:
    """Stops the OS sleeping or blanking the screen, then lets it again.

    This base class is the stub for an OS without an implementation:
    both methods do nothing.
    """

    def __init__(self, *, available: bool, reason: str) -> None:
        self.available = available
        self.reason = reason

    def inhibit_sleep(self) -> None:
        """Keep the system and display awake until :meth:`release`."""

    def release(self) -> None:
        """Return to the OS's normal sleep and screen-blanking rules."""


class _WindowsPower(PowerAdapter):
    """SetThreadExecutionState on the calling thread."""

    def __init__(self, set_thread_execution_state) -> None:
        super().__init__(
            available=True,
            reason="Windows will not sleep or turn off the screen during focus.",
        )
        self._set_state = set_thread_execution_state

    def inhibit_sleep(self) -> None:
        self._set_state_flags(_INHIBIT_FLAGS, "sleep inhibited")

    def release(self) -> None:
        self._set_state_flags(_RELEASE_FLAGS, "sleep released")

    def _set_state_flags(self, flags: int, success_msg: str) -> None:
        # Returns the previous state, or 0 (NULL) on failure.
        if self._set_state(flags) == 0:
            log.warning("SetThreadExecutionState(0x%08X) failed.", flags)
        else:
            log.info("Power: %s.", success_msg)


def create_power() -> PowerAdapter:
    """Choose the power adapter for ``sys.platform``.

    Only Windows has a working adapter in v1.  Any other OS gets a stub
    that does nothing, with a logged warning and a reason for Settings.
    """
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = kernel32.SetThreadExecutionState
        fn.argtypes = [ctypes.c_uint32]
        fn.restype = ctypes.c_uint32
        return _WindowsPower(fn)

    tool = _NOT_BUILT.get(sys.platform)
    if tool is None:
        reason = f"Keeping the computer awake is not supported on {sys.platform}"
    else:
        reason = f"Keeping the computer awake ({tool}) is not built yet on {sys.platform}"
    reason += ", so it may sleep during focus."
    log.warning(reason)
    return PowerAdapter(available=False, reason=reason)
