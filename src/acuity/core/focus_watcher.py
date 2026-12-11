# Focus watcher: polls the foreground window once a second during focus.
# ─────────────────────────────────────────────────────────────────
# Responsibilities:
#   • While running, ask the foreground provider which window is in
#     front once a second, classify it against the focus rules and feed
#     the verdict to a WindowDistractionEngine.
#   • Emit foreground_state_changed when the verdict changes, so the
#     session manager can tell the pipeline (head pose pauses while the
#     window tracker owns an episode).
#   • Emit event_detected with an EventData when an episode fires, the
#     same payload the pipeline emits, so storing, alerting and review
#     work unchanged.
#
# Thread: GUI.  A QObject with a QTimer; polling the foreground window
# is a few cheap system calls, so it needs no thread of its own.
#
# Design:
#   • The session manager starts and stops it: it runs only in FOCUS.
#     Each start builds a fresh engine (no episode carries over a rest,
#     an absence or a pause) and polls at once, so a new pipeline hears
#     the current verdict without waiting a second.
#   • Rules are given, not read here.  No rules classify as UNKNOWN,
#     which leaves head pose alone and never fires: the feature is off.
#   • A provider that is not available (macOS, Linux in v1) reports
#     UNKNOWN rather than polling a stub that would read as "no window"
#     (NEUTRAL); its reason is the adapter's to show.
#   • Only the app basename goes to the engine, never the title, so a
#     window title cannot reach an event, the database or the log.
#   • The clock is an argument so the headless session test can move
#     time by hand; the event timestamp is always the real time.time().
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Iterable

from PySide6.QtCore import QObject, QTimer, Signal

from acuity.core.cv_pipeline import EventData
from acuity.core.focus_rules import FocusRule, classify
from acuity.core.foreground_state import ForegroundState
from acuity.core.window_engine import WindowDistractionEngine
from acuity.system.foreground import ForegroundProvider
from acuity.utils.constants import WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S
from acuity.utils.logger import get_logger

log = get_logger(__name__)

_POLL_INTERVAL_MS = 1000

# Acuity's own windows are neutral.  Run from source (acuity.exe there
# only launches python.exe) they belong to the interpreter; frozen, the
# executable is acuity.exe itself.  Either way it is sys.executable.
_OWN_APP = os.path.basename(sys.executable).lower()


class FocusWatcher(QObject):
    """Turns the foreground window into focus states and window events.

    Parameters
    ----------
    provider : ForegroundProvider
        The foreground adapter to poll.
    rules : iterable of FocusRule
        The user's focus rules; none means the feature is off.
    threshold_s : float
        Unfocused seconds before an episode fires (the engine clamps it).
    clock : callable returning float
        Wall-clock seconds for the engine.
    parent : QObject or None

    Signals
    -------
    foreground_state_changed(ForegroundState)
        The verdict changed, or the watcher just started.
    event_detected(EventData)
        A window-distraction episode passed the threshold.
    """

    foreground_state_changed = Signal(object)
    event_detected = Signal(object)

    def __init__(
        self,
        provider: ForegroundProvider,
        *,
        rules: Iterable[FocusRule] = (),
        threshold_s: float = WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S,
        clock: Callable[[], float] = time.time,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._provider = provider
        self._rules = list(rules)
        self._threshold_s = threshold_s
        self._clock = clock
        self._engine = WindowDistractionEngine(threshold_s)
        self._state: ForegroundState | None = None

        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_INTERVAL_MS)
        self._timer.timeout.connect(self._poll)

    def start(self) -> None:
        """Start polling with a fresh engine (no-op if already running)."""
        if self._timer.isActive():
            return
        self._engine = WindowDistractionEngine(self._threshold_s)
        self._state = None
        self._poll()
        self._timer.start()

    def stop(self) -> None:
        """Stop polling (no-op if not running)."""
        self._timer.stop()

    def _poll(self) -> None:
        if self._provider.available:
            info = self._provider.current()
            state = classify(info, self._rules, own_app=_OWN_APP)
            app = info.app if info is not None else ""
        else:
            state, app = ForegroundState.UNKNOWN, ""

        if state is not self._state:
            self._state = state
            log.debug("Foreground state: %s.", state.value)
            self.foreground_state_changed.emit(state)

        event = self._engine.update(state, self._clock(), app=app)
        if event is not None:
            self.event_detected.emit(
                EventData(
                    event_type=event.event_type,
                    reason=event.reason,
                    duration=event.duration,
                    timestamp=time.time(),
                )
            )
