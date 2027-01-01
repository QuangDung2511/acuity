# Routes events to correct alert type (log / toast / sound / both).
# ─────────────────────────────────────────────────────────────────
# Receives engine events through ``handle_event`` (MainWindow connects
# each focus block's pipeline ``event_detected`` to it) and dispatches
# alerts based on the user's per-category preference from
# ConfigManager.
#
# Thread: GUI.  Toasts go through QSystemTrayIcon and sounds through
# QMediaPlayer, both GUI-thread objects.
#
# Alert modes (constants from acuity/utils/constants.py):
#   log_only             — event is logged only (no user-facing alert)
#   notification_only    — OS-level toast notification via QSystemTrayIcon
#   sound_only           — audio alert via SoundPlayer
#   notification_and_sound — both toast and sound
#
# Per-category config keys (from ConfigManager):
#   alert_distraction     → applies to Distraction_Window
#   alert_fatigue         → applies to Fatigue (alert) events
#   alert_fatigue_warning → applies to Fatigue_Warning events
#
# Head-pose distraction is gone (ADR 0005): a Distraction_Pose event,
# which only past sessions hold, has no alert category.
#
# Test alerts: ``fire_test(kind)`` sends a sample event of that kind
# down the same toast and sound path, in the user's current style, for
# the Settings tab's Test alerts row.  It bypasses SessionManager, so
# nothing is stored, and logs the alert as a test.  The away dialog and
# the rest prompt are the row's to open (ui); this module only reports
# the style it used.
#
# Custom audio config keys (each falls back to the bundled default
# sound in assets/sounds/ when unset — see SoundPlayer):
#   audio_distraction, audio_fatigue_warning, audio_fatigue
#
# Usage (inside MainWindow):
#
#   alert_mgr = AlertManager(parent=self)  # before the tabs
#   alert_mgr.tray_icon = tray             # once the tray exists
#   pipeline.event_detected.connect(alert_mgr.handle_event)
#   # — or directly —
#   alert_mgr.handle_event(event_data)
#   # — a test alert, from Settings —
#   style = alert_mgr.fire_test(TEST_ALERT_MICROSLEEP)
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QSystemTrayIcon

from acuity.core.cv_pipeline import EventData
from acuity.core.sound_player import SoundPlayer
from acuity.utils.config import ConfigManager
from acuity.utils.constants import (
    ALERT_LOG_ONLY,
    ALERT_NOTIFICATION_AND_SOUND,
    ALERT_NOTIFICATION_ONLY,
    ALERT_SOUND_ONLY,
    APP_NAME,
    EVENT_DISTRACTION_WINDOW,
    EVENT_FATIGUE,
    EVENT_FATIGUE_WARNING,
    FATIGUE_ALERT_SUSTAIN_S,
    FATIGUE_WARNING_SUSTAIN_S,
    MICROSLEEP_THRESHOLD_S,
    TEST_ALERT_AWAY,
    TEST_ALERT_DISTRACTION,
    TEST_ALERT_FATIGUE,
    TEST_ALERT_FATIGUE_WARNING,
    TEST_ALERT_MICROSLEEP,
)
from acuity.utils.logger import get_logger

log = get_logger(__name__)

# ── Event type → alert category mapping ─────────────────────────
# Maps EVENT_* constants to the config key prefix used for both
# the alert mode and custom audio path lookups.

_EVENT_CATEGORY: dict[str, str] = {
    EVENT_DISTRACTION_WINDOW: "distraction",
    EVENT_FATIGUE: "fatigue",
    EVENT_FATIGUE_WARNING: "fatigue_warning",  # separate category from alert-tier fatigue
}

# Human-readable titles for toast notifications.
_NOTIFY_TITLES: dict[str, str] = {
    EVENT_DISTRACTION_WINDOW: "Distraction — Window",
    EVENT_FATIGUE: "Fatigue Alert",
    EVENT_FATIGUE_WARNING: "Fatigue Warning",
}

# Notification body templates.
_NOTIFY_BODIES: dict[str, str] = {
    # reason is the app's executable name; window titles never reach it.
    EVENT_DISTRACTION_WINDOW: "Away from your focus apps for {duration:.0f}s ({reason}).",
    EVENT_FATIGUE: "{reason} ({duration:.1f}s).",  # score is debug-only — see plan Decision #5
    EVENT_FATIGUE_WARNING: "Signs of fatigue detected. Consider adjusting.",
}

# The sample event each test alert sends, by kind: (event type, reason,
# duration), as the engine reports it when the real alert fires.  The
# window distraction's is built from the user's threshold instead
# (_test_event).
_TEST_EVENTS: dict[str, tuple[str, str, float]] = {
    TEST_ALERT_FATIGUE_WARNING: (
        EVENT_FATIGUE_WARNING,
        "warning_threshold",
        FATIGUE_WARNING_SUSTAIN_S,
    ),
    TEST_ALERT_FATIGUE: (EVENT_FATIGUE, "alert_threshold", FATIGUE_ALERT_SUSTAIN_S),
    TEST_ALERT_MICROSLEEP: (EVENT_FATIGUE, "microsleep", MICROSLEEP_THRESHOLD_S),
}


class AlertManager(QObject):
    """Dispatches alerts based on event type and user preferences.

    Reads the user's alert mode for each category from
    :class:`ConfigManager` on every event, so changes made in the
    Settings UI take effect immediately without restart.

    Parameters
    ----------
    tray_icon : QSystemTrayIcon or None
        If provided, OS-level toast notifications are sent via
        ``tray_icon.showMessage()``.  If ``None``, notification
        dispatch is silently skipped (useful for headless testing
        or before the tray is initialised).
    parent : QObject or None
        Qt parent.
    """

    def __init__(
        self,
        tray_icon: QSystemTrayIcon | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._tray_icon = tray_icon
        self._cfg = ConfigManager()
        self._sound_player = SoundPlayer(self)

        log.info("AlertManager initialised (tray=%s).", tray_icon is not None)

    # ── Properties ──────────────────────────────────────────────

    @property
    def tray_icon(self) -> QSystemTrayIcon | None:
        return self._tray_icon

    @tray_icon.setter
    def tray_icon(self, icon: QSystemTrayIcon | None) -> None:
        """Set or replace the tray icon (e.g. after delayed init)."""
        self._tray_icon = icon
        log.info("AlertManager tray set (tray=%s).", icon is not None)

    @property
    def sound_player(self) -> SoundPlayer:
        """Access the underlying SoundPlayer (for volume control, etc.)."""
        return self._sound_player

    # ── Public API ──────────────────────────────────────────────

    def handle_event(self, event: EventData) -> None:
        """Dispatch an alert for *event* based on user preferences.

        Parameters
        ----------
        event : EventData
            The engine event to dispatch.  Events whose
            ``event_type`` is not in the known category map
            (e.g. ``EVENT_AWAY``) are logged only — they have no
            configurable alert.
        """
        category = _EVENT_CATEGORY.get(event.event_type)
        if category is None:
            # Away events and other non-alertable types are log-only.
            log.debug(
                "Event '%s' has no alert category — log only.",
                event.event_type,
            )
            return

        mode = self._get_alert_mode(category)

        log.debug(
            "Alert dispatch: type=%s category=%s mode=%s",
            event.event_type,
            category,
            mode,
        )

        if mode == ALERT_LOG_ONLY:
            # Already logged by SessionManager — nothing else to do.
            return

        self._deliver(event, category, mode)

    def fire_test(self, kind: str) -> str | None:
        """Fire a test alert of *kind*, one of ``TEST_ALERT_KINDS``.

        Sends the toast and plays the sound the real alert would, in the
        user's current style for its category, from a sample event worded
        as the engine words it when it fires.  Nothing reaches the
        session manager, so nothing is stored.

        Returns the style used, so the caller can say why a Log Only
        test showed nothing, or ``None`` for away: it has no style, and
        its alert is the away dialog, which the caller opens.
        """
        if kind == TEST_ALERT_AWAY:
            log.info("Test alert: %s (no alert style; its dialog is the alert).", kind)
            return None

        event_type, reason, duration = self._test_event(kind)
        category = _EVENT_CATEGORY[event_type]
        mode = self._get_alert_mode(category)
        log.info("Test alert: %s, style %s.", kind, mode)
        self._deliver(EventData(event_type, reason, duration, time.time()), category, mode)
        return mode

    def announce_rest_start(self, block_number: int, rest_seconds: int) -> None:
        """Announce an automatic focus→rest transition (structured mode).

        Always sends both a toast and a sound, deliberately bypassing the
        per-category ``alert_*`` preferences.  Those settings govern
        *warnings* — advice the user may reasonably want silenced.  This
        is a state change: the session has already switched to rest, and a
        user who misses it keeps working through a break they scheduled.
        Silencing it would leave the app in a state the user cannot infer
        from the screen they are looking at.

        The sound honours a custom ``audio_rest_start`` path like every
        other category, so it can still be replaced — just not muted here.
        """
        minutes = rest_seconds // 60
        seconds = rest_seconds % 60
        duration = f"{minutes} min" if seconds == 0 else f"{minutes}:{seconds:02d}"

        if self._tray_icon is not None and self._tray_icon.isSystemTrayAvailable():
            self._tray_icon.showMessage(
                f"Focus block {block_number} complete",
                f"Rest for {duration}. Press Skip Rest to keep working.",
                QSystemTrayIcon.MessageIcon.Information,
                5000,
            )
        else:
            log.warning("System tray unavailable — rest-start toast skipped.")

        self._play_sound("rest_start")
        log.info(
            "Rest-start announced (block=%d, rest=%ds).",
            block_number,
            rest_seconds,
        )

    def announce_rest_end(self) -> None:
        """Announce that a rest period's timer has run out.

        The counterpart to ``announce_rest_start`` and unconditional for
        the same reason: this is a state change, not advice.  The user is
        by definition *away* — that is what a rest is — so the screen is
        the one surface that cannot be relied on to deliver it, and a
        missed cue means the break silently overruns.  The per-category
        ``alert_*`` preferences govern warnings and do not apply.

        Fires only when the countdown reaches zero, never on skip-rest:
        a skip is a click the user just made, so it needs no announcing.
        See ``SessionManager.rest_timer_expired``.

        The sound honours a custom ``audio_rest_end`` path like every
        other category, so it can still be replaced — just not muted here.
        """
        if self._tray_icon is not None and self._tray_icon.isSystemTrayAvailable():
            self._tray_icon.showMessage(
                "Rest complete",
                "Time's up — switch back to Acuity to start the next block.",
                QSystemTrayIcon.MessageIcon.Information,
                5000,
            )
        else:
            log.warning("System tray unavailable — rest-end toast skipped.")

        self._play_sound("rest_end")
        log.info("Rest-end announced.")

    # ── Private helpers ─────────────────────────────────────────

    def _deliver(self, event: EventData, category: str, mode: str) -> None:
        """Toast and sound *event* as *mode* says (Log Only: neither)."""
        if mode in (ALERT_NOTIFICATION_ONLY, ALERT_NOTIFICATION_AND_SOUND):
            self._send_notification(event)

        if mode in (ALERT_SOUND_ONLY, ALERT_NOTIFICATION_AND_SOUND):
            self._play_sound(category)

    def _test_event(self, kind: str) -> tuple[str, str, float]:
        """The (event type, reason, duration) a test alert of *kind* sends.

        Each is what the engine reports at the moment the real alert
        fires: the sustain time for the two fatigue tiers, the shortest
        microsleep, and for a window distraction the user's threshold,
        naming a made-up app.
        """
        if kind == TEST_ALERT_DISTRACTION:
            threshold_s = self._cfg.get_float("window_distraction_threshold")
            return EVENT_DISTRACTION_WINDOW, "example.exe", threshold_s
        return _TEST_EVENTS[kind]

    def _get_alert_mode(self, category: str) -> str:
        """Look up the user's alert preference for *category*.

        Re-reads from ConfigManager on every call so Settings
        changes are picked up immediately.
        """
        key = f"alert_{category}"
        return self._cfg.get_str(key)

    def _send_notification(self, event: EventData) -> None:
        """Send an OS-level toast notification via QSystemTrayIcon."""
        if self._tray_icon is None:
            log.debug(
                "No tray icon — skipping notification for '%s'.",
                event.event_type,
            )
            return

        if not self._tray_icon.isSystemTrayAvailable():
            log.warning("System tray not available — skipping notification.")
            return

        title = _NOTIFY_TITLES.get(event.event_type, APP_NAME)
        body_template = _NOTIFY_BODIES.get(event.event_type, "")
        body = body_template.format(
            duration=event.duration,
            reason=event.reason or event.event_type,
        )

        self._tray_icon.showMessage(
            title,
            body,
            QSystemTrayIcon.MessageIcon.Information,
            5000,  # display for 5 seconds
        )
        log.debug("Toast sent: %s — %s", title, body)

    def _play_sound(self, category: str) -> None:
        """Play the alert sound for *category* (custom or default)."""
        custom_path = self._get_custom_audio_path(category)
        self._sound_player.play(category, custom_path)

    def _get_custom_audio_path(self, category: str) -> Path | None:
        """Resolve the user's custom audio file for *category*.

        Returns None if no custom path is configured or the file
        does not exist.
        """
        path = self._cfg.get_path(f"audio_{category}")
        if path is not None and path.is_file():
            return path
        return None

    # ── Dunder helpers ──────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"<AlertManager tray={'yes' if self._tray_icon else 'no'} sound={self._sound_player!r}>"
        )
