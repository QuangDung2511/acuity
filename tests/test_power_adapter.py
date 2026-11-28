# Tests for the power adapter (create_power).
# ─────────────────────────────────────────────────────────────────
# The adapter keeps the computer awake during a focus block.  kernel32
# is replaced by a recorder, so the tests run on every OS and never
# change the real power state.  Expected flag values come from the
# Win32 documentation for SetThreadExecutionState (WinBase.h), not from
# the module's own constants.  Whether Windows honours the call is the
# by-hand check: `powercfg /requests` lists Acuity during focus.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import logging
import sys

import pytest

from acuity.system import power

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


class _FakeSetThreadExecutionState:
    """Stands in for kernel32.SetThreadExecutionState."""

    def __init__(self, result: int) -> None:
        self.result = result
        self.flags: list[int] = []

    def __call__(self, flags: int) -> int:
        self.flags.append(flags)
        return self.result


@pytest.fixture()
def fake_kernel32(monkeypatch):
    """Make create_power() see Windows, with a recording kernel32."""
    fn = _FakeSetThreadExecutionState(result=ES_CONTINUOUS)

    class _Kernel32:
        SetThreadExecutionState = fn

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(power.ctypes, "WinDLL", lambda *a, **k: _Kernel32(), raising=False)
    return fn


def test_windows_keeps_system_and_display_awake_then_clears(fake_kernel32):
    """During focus neither the computer nor the screen may sleep (a
    blanked screen hides the timer; sleep stops the camera).  Release
    clears both flags, so normal power behaviour returns at once."""
    adapter = power.create_power()
    assert adapter.available

    adapter.inhibit_sleep()
    adapter.release()

    assert fake_kernel32.flags == [
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED,
        ES_CONTINUOUS,
    ]


def test_windows_call_failure_is_logged(fake_kernel32, caplog):
    """SetThreadExecutionState returns 0 on failure.  The computer may
    then sleep mid-focus, so the failure must reach the log."""
    fake_kernel32.result = 0
    adapter = power.create_power()

    with caplog.at_level(logging.WARNING, logger=power.__name__):
        adapter.inhibit_sleep()

    assert "SetThreadExecutionState" in caplog.text


@pytest.mark.parametrize("platform", ["darwin", "linux", "freebsd"])
def test_other_platforms_report_unavailable_and_do_nothing(monkeypatch, platform):
    """Only Windows is built for v1.  Elsewhere Settings must say the
    computer may sleep during focus, and a session still runs."""
    monkeypatch.setattr(sys, "platform", platform)

    adapter = power.create_power()
    adapter.inhibit_sleep()
    adapter.release()

    assert not adapter.available
    assert "sleep" in adapter.reason
