# Headless end-to-end session: real SessionManager, pipeline thread and DB.
# ─────────────────────────────────────────────────────────────────
# Drives a whole session through the real Qt wiring with no camera and
# no private files, so it runs in CI on every OS:
#
#   idle → calibrating → focus → head-pose event → DB row → rest
#        → second block (fresh pipeline) → one more event → end
#
# and, through the real MainWindow, the event review: with the
# review_events setting on, the review dialog is requested at rest
# start and at session end; with it off, never.
#
# Seams:
#   • Frame source: acuity.system.camera.open_source is replaced by a
#     synthetic source of blank frames.  The camera manager, pipeline
#     thread, engines, signals and DB are the real ones.
#   • Face and pose analyzers: replaced by stand-ins that report a face
#     looking at the screen or turned away, as the test scripts it.
#     MediaPipe finds no face in a synthetic frame, and no recorded
#     face can ship with the repo, so this is the only way a detection
#     event can happen in CI.  The private-video tests in
#     test_session_manager.py cover the real analyzers locally.
#   • Timing: calibration is shortened to 0.3 s and the head-pose
#     minimum threshold lowered, so the test takes seconds, not 30 s.
#   • Review dialog: replaced by a stand-in that records what it was
#     asked to show and returns "Skip", since a real modal would block.
#     The sound player is stubbed too (conftest.silent_sound_player).
#
#   • Foreground window: acuity.system.foreground.create_foreground is
#     replaced by a provider that reports whatever window the test puts
#     in front, focus rules are saved to the settings as the Settings
#     tab saves them, and the session manager's FocusWatcher is given a
#     clock the test advances, so a 30 s stretch off focus work takes
#     one real poll instead of 30 s.
#
# What it catches: PySide6 signal-wiring breaks between the pipeline
# thread and the session manager, events that never reach the DB, and
# pipeline signals connected again on each focus block (which would
# log every event twice from the second block on).  For the window
# tracker: polling outside FOCUS, window events that never reach the
# DB or the alerts, a title leaking into the reason or the log, a
# switched-off tracker still reading windows, broken saved rules
# failing silently, and a window episode raising a head-pose alert.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import functools
import logging

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog

import acuity.core.alert_manager as alert_manager
import acuity.core.cv_pipeline as cv_pipeline
import acuity.core.distraction_engine as distraction_engine
import acuity.core.session_manager as session_manager
import acuity.db.database as database
from acuity.core.calibration import CalibrationRunner
from acuity.core.face_mesh import FaceResult
from acuity.core.focus_watcher import FocusWatcher
from acuity.core.foreground_state import ForegroundState
from acuity.core.pose_tracker import PoseResult
from acuity.core.session_manager import SessionManager, SessionState
from acuity.db import queries
from acuity.system import camera, foreground
from acuity.system.foreground import ForegroundInfo, ForegroundProvider
from acuity.ui import main_window
from acuity.utils.config import ConfigManager
from acuity.utils.constants import (
    ALERT_SOUND_ONLY,
    EVENT_DISTRACTION_POSE,
    EVENT_DISTRACTION_WINDOW,
    WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S,
)

_WAIT_MS = 10_000


class _Scene:
    """What the stand-in analyzers report; the test flips it mid-run."""

    def __init__(self) -> None:
        self.head_yaw = 0.0  # degrees from the screen; > 40 counts as turned away
        self.present = True  # False: no face and no body, so the user is away


class _SyntheticSource:
    """A FrameSource of blank frames, recording its open/release."""

    def __init__(self, log: list[str]) -> None:
        self._log = log
        self._open = True
        log.append("open")

    def isOpened(self) -> bool:
        return self._open

    def read(self):
        if not self._open:
            return False, None
        return True, np.zeros((240, 320, 3), dtype=np.uint8)

    def release(self) -> None:
        if self._open:
            self._open = False
            self._log.append("release")

    def get(self, prop_id: int) -> float:
        return 0.0

    def getBackendName(self) -> str:
        return "synthetic"


class _FakeFaceMesh:
    def __init__(self, scene: _Scene) -> None:
        self._scene = scene

    def process(self, frame) -> FaceResult:
        return FaceResult(
            ear_left=0.30,
            ear_right=0.30,
            ear_avg=0.30,
            mar=0.05,
            pitch=0.0,
            yaw=0.0,
            roll=0.0,
            face_detected=self._scene.present,
            head_pitch=0.0,
            head_yaw=self._scene.head_yaw,
        )

    def close(self) -> None:
        pass


class _FakePose:
    def __init__(self, scene: _Scene) -> None:
        self._scene = scene

    def process(self, frame) -> PoseResult:
        return PoseResult(landmarks=None, pose_detected=self._scene.present)

    def close(self) -> None:
        pass


@pytest.fixture()
def stubs(monkeypatch, qtbot):
    """Synthetic camera, stand-in analyzers and a fresh DB.

    Yields (scene, source_log).
    """
    scene = _Scene()
    source_log: list[str] = []

    def open_source(spec):
        return _SyntheticSource(source_log)

    monkeypatch.setattr(camera, "open_source", open_source)
    monkeypatch.setattr(cv_pipeline, "FaceMeshAnalyzer", lambda: _FakeFaceMesh(scene))
    monkeypatch.setattr(cv_pipeline, "PoseAnalyzer", lambda: _FakePose(scene))
    monkeypatch.setattr(
        cv_pipeline, "CalibrationRunner", functools.partial(CalibrationRunner, duration_s=0.3)
    )
    monkeypatch.setattr(distraction_engine, "HEAD_POSE_THRESHOLD_MIN_S", 0.0)
    ConfigManager().set("head_pose_threshold", 0.5)

    # get_db() caches its path; give this test its own DB under tmp_path.
    monkeypatch.setattr(database, "_instance", None)
    db = database.get_db()
    db.connect()

    yield scene, source_log

    db.close()


@pytest.fixture()
def harness(stubs):
    """A SessionManager on a fresh DB, fed by the synthetic source."""
    scene, source_log = stubs
    sm = SessionManager()
    states: list[str] = []
    logged: list[str] = []
    sm.state_changed.connect(states.append)
    sm.event_logged.connect(logged.append)

    yield sm, scene, source_log, states, logged

    if sm.state != SessionState.IDLE:
        sm.end_session()
    sm._stop_all_timers()


def _turn_away_until_logged(qtbot, scene: _Scene, logged: list[str], count: int) -> None:
    """Turn the head away until the count-th event is logged, then back."""
    scene.head_yaw = 90.0
    qtbot.waitUntil(lambda: len(logged) >= count, timeout=_WAIT_MS)
    scene.head_yaw = 0.0


def test_session_runs_end_to_end_through_the_real_pipeline(qtbot, harness):
    """A head turn during focus becomes exactly one DB event per episode,
    across two focus blocks that each get a fresh pipeline."""
    sm, scene, source_log, states, logged = harness

    # ── Block 1: calibrate, focus, one event, rest ──────────────
    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    assert states[:2] == ["CALIBRATING", "FOCUS"]

    _turn_away_until_logged(qtbot, scene, logged, 1)
    qtbot.wait(300)  # a duplicate connection would deliver a second copy
    events = queries.get_events_for_session(sm.session_id)
    assert [(e.event_type, e.reason) for e in events] == [(EVENT_DISTRACTION_POSE, "head_turn")]
    assert len(logged) == 1
    first_block_id = events[0].block_id

    sm.request_rest()
    assert sm.state == SessionState.REST
    assert sm.pipeline is None
    assert source_log == ["open", "release"]  # camera released for the rest

    # ── Block 2: a new pipeline, still one log line per event ──
    sm.skip_rest()
    sm.begin_next_block()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    assert sm.block_number == 2

    _turn_away_until_logged(qtbot, scene, logged, 2)
    qtbot.wait(300)
    events = queries.get_events_for_session(sm.session_id)
    assert len(events) == 2
    assert len(logged) == 2
    assert events[1].block_id != first_block_id

    # ── End ─────────────────────────────────────────────────────
    session_id = sm.session_id
    sm.end_session()
    assert sm.state == SessionState.IDLE
    assert queries.get_session(session_id).end_time is not None
    assert source_log == ["open", "release", "open", "release"]


def test_unfocused_window_pauses_head_pose_through_the_pipeline(qtbot, harness):
    """While the window tracker reports an unfocused app, a turned head
    raises nothing (that episode is the window tracker's); once the
    foreground is back on focus work the same turn fires."""
    sm, scene, _, _, logged = harness

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)

    sm.pipeline.set_foreground_state(ForegroundState.UNFOCUSED)
    scene.head_yaw = 90.0
    qtbot.wait(1500)  # three times the 0.5 s threshold
    assert logged == []

    sm.pipeline.set_foreground_state(ForegroundState.FOCUS)
    qtbot.waitUntil(lambda: len(logged) == 1, timeout=_WAIT_MS)
    scene.head_yaw = 0.0


class _FakeReviewDialog:
    """Stands in for EventReviewDialog: records each request, then Skip."""

    requests: list[tuple[str, list[str]]] = []

    def __init__(self, events, status, parent=None) -> None:
        self.requests.append((status, [e.event_type for e in events]))

    def exec(self) -> QDialog.DialogCode:
        return QDialog.DialogCode.Rejected

    def labels(self) -> dict[int, str]:
        return {}


@pytest.mark.parametrize("review_events", [True, False])
def test_review_dialog_follows_the_review_events_setting(
    qtbot, monkeypatch, stubs, silent_sound_player, review_events
):
    """Rating alerts is opt-in: with review_events on, the block's events
    are put to the user when the rest starts and again at session end
    (a skipped review comes back); with it off, the user is never asked."""
    scene, _ = stubs
    monkeypatch.setattr(_FakeReviewDialog, "requests", [])
    monkeypatch.setattr(main_window, "EventReviewDialog", _FakeReviewDialog)
    ConfigManager().set("review_events", review_events)

    window = main_window.MainWindow()
    qtbot.addWidget(window)
    sm = window._session_mgr
    logged: list[str] = []
    sm.event_logged.connect(logged.append)

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    _turn_away_until_logged(qtbot, scene, logged, 1)

    sm.request_rest()
    qtbot.wait(100)  # the review opens one event-loop turn after REST
    sm.end_session()
    qtbot.wait(100)  # and the session-end review one turn after that

    if review_events:
        assert _FakeReviewDialog.requests == [
            ("Block 1 review.", [EVENT_DISTRACTION_POSE]),
            ("Session review.", [EVENT_DISTRACTION_POSE]),
        ]
    else:
        assert _FakeReviewDialog.requests == []


# ── Window tracker ──────────────────────────────────────────────

_CODE = ForegroundInfo(app="code.exe", title="main.py - acuity")
# A title that must never reach the database: only the app may.
_BROWSER = ForegroundInfo(app="firefox.exe", title="Private chat with a friend")


class _FakeForeground(ForegroundProvider):
    """Reports the window the test puts in front, counting each poll."""

    def __init__(self) -> None:
        super().__init__(available=True, reason="fake")
        self.window: ForegroundInfo | None = _CODE
        self.polls = 0

    def current(self) -> ForegroundInfo | None:
        self.polls += 1
        return self.window


class _Clock:
    """Wall-clock seconds the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def desk(monkeypatch, stubs):
    """The window tracker's view of the desk: what is in front, the clock.

    Settings turn window tracking on with one rule naming code.exe, and
    the session manager's watcher gets the fake clock; everything else
    about the watcher is the real one.
    Yields (provider, clock).
    """
    provider = _FakeForeground()
    clock = _Clock()
    cfg = ConfigManager()
    cfg.set("focus_windows_enabled", True)
    cfg.set_json("focus_rules", [{"kind": "app", "pattern": "code.exe"}])
    monkeypatch.setattr(foreground, "create_foreground", lambda: provider)
    monkeypatch.setattr(
        session_manager, "FocusWatcher", functools.partial(FocusWatcher, clock=clock)
    )
    return provider, clock


def _wander_off_until_logged(qtbot, provider, clock, logged: list[str], count: int) -> None:
    """Bring the browser to the front past the threshold, until the count-th event."""
    provider.window = _BROWSER
    polls = provider.polls
    qtbot.waitUntil(lambda: provider.polls > polls, timeout=_WAIT_MS)  # episode starts
    clock.now += WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S + 1.0
    qtbot.waitUntil(lambda: len(logged) >= count, timeout=_WAIT_MS)


def test_a_stretch_off_focus_work_is_one_window_event(qtbot, desk, harness):
    """Thirty seconds in a browser during focus is one Distraction_Window
    row, named by the app and never by the window title, however long
    the stretch goes on: one alert per episode, not one per poll."""
    provider, clock = desk
    sm, _, _, _, logged = harness

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    _wander_off_until_logged(qtbot, provider, clock, logged, 1)

    clock.now += 60.0  # still in the browser
    polls = provider.polls
    qtbot.waitUntil(lambda: provider.polls >= polls + 2, timeout=_WAIT_MS)

    events = queries.get_events_for_session(sm.session_id)
    assert [(e.event_type, e.reason) for e in events] == [(EVENT_DISTRACTION_WINDOW, "firefox.exe")]
    assert len(logged) == 1


def _assert_not_polling(qtbot, provider) -> None:
    polls = provider.polls
    qtbot.wait(1500)  # a running watcher would poll at least once
    assert provider.polls == polls


def _assert_polling(qtbot, provider) -> None:
    polls = provider.polls
    qtbot.waitUntil(lambda: provider.polls >= polls + 2, timeout=_WAIT_MS)


def test_window_tracker_watches_only_during_focus(qtbot, desk, harness):
    """The foreground window is only the user's business while they are
    meant to be working: pause, absence and rest stop the polling, and
    each return to focus starts it again."""
    provider, _ = desk
    sm, scene, _, _, _ = harness

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    _assert_polling(qtbot, provider)

    sm.pause()
    _assert_not_polling(qtbot, provider)
    sm.resume()
    _assert_polling(qtbot, provider)

    scene.present = False
    qtbot.waitUntil(lambda: sm.state == SessionState.AWAY, timeout=_WAIT_MS)
    _assert_not_polling(qtbot, provider)
    scene.present = True
    sm.continue_from_away()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    _assert_polling(qtbot, provider)

    sm.request_rest()
    _assert_not_polling(qtbot, provider)


def test_a_window_episode_raises_no_head_pose_event(qtbot, desk, harness):
    """Looking away at a browser is one distraction, so it is one alert:
    the window tracker owns the episode and head pose stays quiet, even
    though the head is turned for many times its threshold."""
    provider, clock = desk
    sm, scene, _, _, logged = harness

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    provider.window = _BROWSER
    polls = provider.polls
    # The head turns once the watcher has seen the browser: within one
    # poll in real use, but the test's head-pose threshold is shorter.
    qtbot.waitUntil(lambda: provider.polls > polls, timeout=_WAIT_MS)
    scene.head_yaw = 90.0
    clock.now += WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S + 1.0
    qtbot.waitUntil(lambda: len(logged) >= 1, timeout=_WAIT_MS)
    qtbot.wait(1500)  # three times the 0.5 s head-pose threshold
    scene.head_yaw = 0.0

    events = queries.get_events_for_session(sm.session_id)
    assert [e.event_type for e in events] == [EVENT_DISTRACTION_WINDOW]


def test_a_window_event_alerts_like_any_other(qtbot, desk, silent_sound_player):
    """A window distraction is a distraction: through the real MainWindow
    it plays the distraction alert the user chose, as head pose does."""
    provider, clock = desk
    ConfigManager().set("alert_distraction", ALERT_SOUND_ONLY)
    window = main_window.MainWindow()
    qtbot.addWidget(window)
    sm = window._session_mgr
    logged: list[str] = []
    sm.event_logged.connect(logged.append)

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    _wander_off_until_logged(qtbot, provider, clock, logged, 1)
    sm.end_session()

    sounds = [c.args[0] for c in alert_manager.SoundPlayer.return_value.play.call_args_list]
    assert sounds == ["distraction"]


@pytest.mark.parametrize("log_titles", [False, True])
def test_window_titles_reach_the_log_only_when_asked(qtbot, desk, harness, caplog, log_titles):
    """A window title can say who the user is talking to, so it is
    private: with title logging off (the default) no title reaches the
    database or the log.  Turned on, titles are logged to help the user
    write title rules; the event's reason is still the app alone."""
    provider, clock = desk
    sm, _, _, _, logged = harness
    ConfigManager().set("log_window_titles", log_titles)

    with caplog.at_level(logging.DEBUG):
        sm.start_session()
        qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
        _wander_off_until_logged(qtbot, provider, clock, logged, 1)
        sm.end_session()

    events = queries.get_events_for_session(sm.session_id)
    assert [e.reason for e in events] == ["firefox.exe"]
    assert (_BROWSER.title in caplog.text) is log_titles


def test_window_tracking_switched_off_never_looks_at_the_screen(qtbot, desk, harness):
    """With window tracking off, the foreground window is not read at
    all during focus, rules or not: off means off."""
    provider, _ = desk
    sm, _, _, _, _ = harness
    ConfigManager().set("focus_windows_enabled", False)

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    _assert_not_polling(qtbot, provider)


def test_unreadable_saved_rules_turn_window_tracking_off_loudly(qtbot, desk, harness, caplog):
    """A saved rule that no longer makes sense (here a broken title
    regex) means no rules, so no window alerts, and the log says why
    instead of the feature dying silently."""
    provider, clock = desk
    sm, _, _, _, logged = harness
    ConfigManager().set_json("focus_rules", [{"kind": "title", "pattern": "("}])

    with caplog.at_level(logging.WARNING):
        sm.start_session()
        qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    provider.window = _BROWSER
    clock.now += WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S + 1.0
    qtbot.wait(1500)  # a running watcher would poll at least once

    assert logged == []
    assert any("focus rules" in r.getMessage().lower() for r in caplog.records)
