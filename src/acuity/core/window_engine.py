# Window distraction: one alert per sustained stretch off focus work.
# ─────────────────────────────────────────────────────────────────
# Responsibilities:
#   • Turn a stream of ForegroundState verdicts into window-distraction
#     episodes, and return one Distraction_Window event per episode
#     once its unfocused time passes the threshold.
#
# Thread: pure.  No Qt and no I/O; the window tracker calls update()
# on the GUI thread once per poll, passing the time in.
#
# Design:
#   • Time is an argument (wall-clock seconds), never read here, so the
#     engine is tested with irregular steps and does not depend on the
#     poll rate.  Each update credits the time since the previous one
#     to the state seen then (sample and hold).
#   • An episode starts on UNFOCUSED.  Only unfocused time counts toward
#     the threshold; a peek back at focus work pauses the count rather
#     than resetting it.
#   • The episode ends once FOCUS has held for WINDOW_RETURN_GRACE_S in
#     a row, so a quick peek back neither ends it nor allows a second
#     alert.
#   • NEUTRAL (lock screen, shell, Acuity itself) is time passing
#     through: it neither advances, starts nor ends an episode.  It
#     does break a return in progress, which must then hold its full
#     grace again: focus 2 s, lock screen, focus 1 s is not a return.
#   • UNKNOWN means the feature went off (no rules); the episode is
#     dropped so nothing carries over when it comes back.
#   • The event reason is the app basename in front when the episode
#     fires.  The engine is only ever given the app, never the window
#     title, so a title cannot reach the database or logs from here.
#
# Thresholds sourced from acuity/utils/constants.py.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

from dataclasses import dataclass

from acuity.core.foreground_state import ForegroundState
from acuity.utils.constants import (
    EVENT_DISTRACTION_WINDOW,
    WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S,
    WINDOW_DISTRACTION_THRESHOLD_MAX_S,
    WINDOW_DISTRACTION_THRESHOLD_MIN_S,
    WINDOW_RETURN_GRACE_S,
)
from acuity.utils.logger import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class WindowDistractionEvent:
    """Returned by :meth:`WindowDistractionEngine.update` when an episode fires.

    Attributes
    ----------
    event_type : str
        ``EVENT_DISTRACTION_WINDOW``.
    reason : str
        Executable basename of the app in front when the episode fired.
    duration : float
        Unfocused seconds in the episode when it fired.
    """

    event_type: str
    reason: str
    duration: float


class WindowDistractionEngine:
    """Window-distraction detector: one event per sustained episode.

    Parameters
    ----------
    threshold_s : float
        Unfocused seconds before an episode fires.  Clamped to
        ``[WINDOW_DISTRACTION_THRESHOLD_MIN_S, WINDOW_DISTRACTION_THRESHOLD_MAX_S]``.
    """

    def __init__(self, threshold_s: float = WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S) -> None:
        self._threshold_s = max(
            WINDOW_DISTRACTION_THRESHOLD_MIN_S,
            min(WINDOW_DISTRACTION_THRESHOLD_MAX_S, threshold_s),
        )
        self._last_state: ForegroundState | None = None
        self._last_now: float | None = None
        self._reset_episode()
        log.info("WindowDistractionEngine initialised (threshold=%.1fs).", self._threshold_s)

    def update(
        self, state: ForegroundState, now: float, *, app: str
    ) -> WindowDistractionEvent | None:
        """Advance the engine to *now* with the latest verdict.

        Parameters
        ----------
        state : ForegroundState
            The classifier's verdict on the window in front at *now*.
        now : float
            Wall-clock seconds.  Steps may be irregular; a step that
            goes backwards is credited as zero.
        app : str
            Executable basename of the window in front, used as the
            event reason.  Never pass the window title.

        Returns
        -------
        WindowDistractionEvent or None
            The event, on the one update where the episode passes the
            threshold; otherwise None.
        """
        if self._last_now is not None and self._last_state is not None:
            self._credit(self._last_state, max(0.0, now - self._last_now))
        self._last_state, self._last_now = state, now

        if self._in_episode and self._focus_s >= WINDOW_RETURN_GRACE_S:
            log.debug("Window episode ended: back at focus work.")
            self._reset_episode()

        if state is ForegroundState.UNFOCUSED:
            self._in_episode = True
            self._focus_s = 0.0
            self._app = app
        elif state is ForegroundState.NEUTRAL:
            self._focus_s = 0.0
        elif state is ForegroundState.UNKNOWN and self._in_episode:
            log.debug("Window episode dropped: focus rules are off.")
            self._reset_episode()

        if self._in_episode and not self._fired and self._unfocused_s >= self._threshold_s:
            self._fired = True
            log.info("Window distraction after %.1f s unfocused.", self._unfocused_s)
            return WindowDistractionEvent(
                event_type=EVENT_DISTRACTION_WINDOW,
                reason=self._app,
                duration=self._unfocused_s,
            )
        return None

    def _credit(self, state: ForegroundState, dt: float) -> None:
        """Credit *dt* seconds held in *state* to the open episode."""
        if not self._in_episode:
            return
        if state is ForegroundState.UNFOCUSED:
            self._unfocused_s += dt
        elif state is ForegroundState.FOCUS:
            self._focus_s += dt

    def _reset_episode(self) -> None:
        self._in_episode = False
        self._fired = False
        self._unfocused_s = 0.0
        self._focus_s = 0.0
        self._app = ""
