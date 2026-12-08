# Foreground state: is the window in front the user's focus work?
# ─────────────────────────────────────────────────────────────────
# The shared vocabulary between the window tracker, which decides the
# state from the foreground app and the user's focus rules, and the
# head-pose distraction engine, which pauses its timer while the state
# is UNFOCUSED so one distraction never raises two alerts.
#
# Thread: pure (a value type, no logic).
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

from enum import Enum


class ForegroundState(Enum):
    """What the foreground window says about the user's focus.

    FOCUS
        A window the focus rules name as focus work.
    UNFOCUSED
        A window the rules do not cover: the window tracker owns the
        distraction episode, so the head-pose timer pauses.
    NEUTRAL
        Neither focus nor distraction: Acuity's own window, the lock
        screen or no window, the desktop, a task switcher.  Head pose
        runs as under FOCUS.
    UNKNOWN
        No verdict: the tracker is unavailable or there are no rules.
        Head pose runs as under FOCUS.
    """

    FOCUS = "focus"
    UNFOCUSED = "unfocused"
    NEUTRAL = "neutral"
    UNKNOWN = "unknown"
