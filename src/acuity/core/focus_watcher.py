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
#   • Settings are read from config at each start: the on/off switch,
#     the rules, the threshold and title logging.  A change made in
#     Settings applies from the next entry to FOCUS, which every pause,
#     absence and rest goes through.
#   • Off, or no rules: the verdict is UNKNOWN, which leaves head pose
#     alone and never fires, and the foreground window is not read.
#     Saved rules that no longer parse count as no rules, with a
#     warning in the log (the Settings tab shows it too).
#   • A provider that is not available (macOS, Linux in v1) reports
#     UNKNOWN rather than polling a stub that would read as "no window"
#     (NEUTRAL); its reason is the adapter's to show.
#   • Only the app basename goes to the engine, never the title, so a
#     window title cannot reach an event or the database.  The log gets
#     each window's title only when the user turns on log_window_titles.
#   • The clock is an argument so the headless session test can move
#     time by hand; the event timestamp is always the real time.time().
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal

from acuity.core.cv_pipeline import EventData
from acuity.core.focus_rules import FocusRule, classify, rules_from_data
from acuity.core.foreground_state import ForegroundState
from acuity.core.window_engine import WindowDistractionEngine
from acuity.system.foreground import ForegroundInfo, ForegroundProvider
from acuity.utils.config import ConfigManager
from acuity.utils.logger import get_logger

log = get_logger(__name__)

_POLL_INTERVAL_MS = 1000

# Acuity's own windows are neutral.  Run from source (acuity.exe there
# only launches python.exe) they belong to the interpreter; frozen, the
# executable is acuity.exe itself.  Either way it is sys.executable.
OWN_APP = os.path.basename(sys.executable).lower()


class FocusWatcher(QObject):
    """Turns the foreground window into focus states and window events.

    Parameters
    ----------
    provider : ForegroundProvider
        The foreground adapter to poll.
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
        clock: Callable[[], float] = time.time,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._provider = provider
        self._clock = clock
        self._cfg = ConfigManager()
        # Read from config by start(); _poll never runs before it.
        self._rules: list[FocusRule] = []
        self._log_titles = False
        self._logged_window: ForegroundInfo | None = None
        self._engine: WindowDistractionEngine | None = None
        self._state: ForegroundState | None = None

        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_INTERVAL_MS)
        self._timer.timeout.connect(self._poll)

    def start(self) -> None:
        """Read the settings and start polling with a fresh engine.

        A no-op if already running.
        """
        if self._timer.isActive():
            return
        cfg = self._cfg
        self._rules = []
        if cfg.get_bool("focus_windows_enabled"):
            try:
                self._rules = rules_from_data(cfg.get_json("focus_rules"))
            except ValueError as exc:
                log.warning(
                    "Saved focus rules are invalid (%s); window tracking has no rules.", exc
                )
        self._log_titles = cfg.get_bool("log_window_titles")
        self._logged_window = None
        self._engine = WindowDistractionEngine(
            threshold_s=cfg.get_float("window_distraction_threshold")
        )
        self._state = None
        self._poll()
        self._timer.start()

    def stop(self) -> None:
        """Stop polling (no-op if not running)."""
        self._timer.stop()

    def _poll(self) -> None:
        assert self._engine is not None, "FocusWatcher polled before start()"
        info = None
        if self._provider.available and self._rules:
            info = self._provider.current()
            state = classify(info, self._rules, own_app=OWN_APP)
            app = info.app if info is not None else ""
        else:
            state, app = ForegroundState.UNKNOWN, ""

        if state is not self._state:
            self._state = state
            log.debug("Foreground state: %s.", state.value)
            self.foreground_state_changed.emit(state)

        if self._log_titles and info is not None and info != self._logged_window:
            self._logged_window = info
            log.debug("Window in front: %s: %r.", info.app, info.title)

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
