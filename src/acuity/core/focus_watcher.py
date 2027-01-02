# Focus watcher: polls the foreground window once a second during focus.
# ─────────────────────────────────────────────────────────────────
# Responsibilities:
#   • While running, ask the foreground provider which window is in
#     front once a second, classify it against the focus and distraction
#     rules and feed the foreground state to a WindowDistractionEngine.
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
#     an absence or a pause) and polls at once, so a window already in
#     front when focus starts counts from that moment.
#   • The on/off switch and both rule lists are read from config on
#     each poll, so a rule saved mid-block (in Settings, or anywhere
#     else that saves one) applies at the next check.  They are parsed
#     again only when a saved value changed.  The threshold and title
#     logging are read at each start: a change applies from the next
#     entry to FOCUS, which every pause, absence and rest goes through.
#   • Off, or no focus rules: the verdict is UNKNOWN, which never
#     fires, and the foreground window is not read.
#     Saved focus rules that no longer parse count as no rules, and
#     broken distraction rules as none (their windows then count as
#     unclassified, still unfocused), each with one warning in the log
#     per change (the Settings tab shows it too).
#   • The log records each change of foreground state, and whether the
#     window is unclassified, but never a browser's site name: that is
#     part of a title.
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
from acuity.core.focus_rules import Rule, Verdict, classify, rules_from_data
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
    event_detected(EventData)
        A window-distraction episode passed the threshold.
    """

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
        # Rules are read by _read_rules() on each poll; the saved values
        # they came from, so a poll re-reads them only after a change.
        self._focus_rules: list[Rule] = []
        self._distraction_rules: list[Rule] = []
        self._saved_rules: tuple[bool, str, str] | None = None
        # Read from config by start(); _poll never runs before it.
        self._log_titles = False
        self._logged_window: ForegroundInfo | None = None
        self._logged_state: tuple[ForegroundState, bool] | None = None
        self._engine: WindowDistractionEngine | None = None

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
        self._log_titles = cfg.get_bool("log_window_titles")
        self._logged_window = None
        self._logged_state = None
        self._engine = WindowDistractionEngine(
            threshold_s=cfg.get_float("window_distraction_threshold")
        )
        self._poll()
        self._timer.start()

    def stop(self) -> None:
        """Stop polling (no-op if not running)."""
        self._timer.stop()

    def _read_rules(self) -> None:
        """Take up the tracking switch and both rule lists as saved now.

        Parsed again only when a saved value changed, so a broken list
        is reported once per change, not once a second.
        """
        cfg = self._cfg
        enabled = cfg.get_bool("focus_windows_enabled")
        saved = (enabled, cfg.get_str("focus_rules"), cfg.get_str("distraction_rules"))
        if saved == self._saved_rules:
            return
        self._saved_rules = saved
        self._focus_rules = []
        self._distraction_rules = []
        if not enabled:
            return
        try:
            self._focus_rules = rules_from_data(cfg.get_json("focus_rules"))
        except ValueError as exc:
            log.warning("Saved focus rules are invalid (%s); window tracking has no rules.", exc)
        try:
            self._distraction_rules = rules_from_data(cfg.get_json("distraction_rules"))
        except ValueError as exc:
            log.warning(
                "Saved distraction rules are invalid (%s); the windows they named"
                " count as unclassified.",
                exc,
            )

    def _poll(self) -> None:
        assert self._engine is not None, "FocusWatcher polled before start()"
        self._read_rules()
        info = None
        if self._provider.available and self._focus_rules:
            info = self._provider.current()
            verdict = classify(info, self._focus_rules, self._distraction_rules, own_app=OWN_APP)
            app = info.app if info is not None else ""
        else:
            verdict, app = Verdict(ForegroundState.UNKNOWN), ""
        state = verdict.state

        # The site name is part of a title: it stays out of this line.
        if (state, verdict.unclassified) != self._logged_state:
            self._logged_state = (state, verdict.unclassified)
            log.debug(
                "Foreground state: %s%s.",
                state.value,
                ", unclassified" if verdict.unclassified else "",
            )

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
