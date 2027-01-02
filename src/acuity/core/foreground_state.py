# Foreground state: is the window in front the user's focus work?
# ─────────────────────────────────────────────────────────────────
# The shared vocabulary between the focus rules, which decide the state
# from the foreground app, and the window engine, which times the
# unfocused stretches.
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
        A window a distraction rule names, or one no rule names (an
        unclassified window): its time counts toward a
        window-distraction episode.
    NEUTRAL
        Neither focus nor distraction: Acuity's own window, the lock
        screen or no window, the desktop, a task switcher.
    UNKNOWN
        No verdict: the tracker is unavailable or off, or there are no
        focus rules.
    """

    FOCUS = "focus"
    UNFOCUSED = "unfocused"
    NEUTRAL = "neutral"
    UNKNOWN = "unknown"
