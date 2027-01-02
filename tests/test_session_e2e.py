# Headless end-to-end session: real SessionManager, pipeline thread and DB.
# ─────────────────────────────────────────────────────────────────
# Drives a whole session through the real Qt wiring with no camera and
# no private files, so it runs in CI on every OS:
#
#   idle → calibrating → focus → window event → DB row → rest
#        → second block (fresh pipeline) → one more event → end
#
# and, through the real MainWindow, the prompts at rest start and
# session end: with the review_events setting on, the review dialog is
# requested at both; with it off, never.  With ask_sleepiness_rating
# on, the sleepiness rating opens first, before the review, and its
# answer is saved with the block it describes; with it off, never.
# Test alerts fired from the Settings tab, before a session and
# mid-block, store nothing and leave the session as it was.
#
# Seams:
#   • Frame source: acuity.system.camera.open_source is replaced by a
#     synthetic source of blank frames.  The camera manager, pipeline
#     thread, engines, signals and DB are the real ones.
#   • Face and pose analyzers: replaced by stand-ins that report a face
#     looking at the screen or down, a body without the face, or nobody,
#     as the test scripts it.  MediaPipe finds no face in a synthetic
#     frame, and no recorded face can ship with the repo, so this is the
#     only way presence can change in CI.  The private-video tests in
#     test_session_manager.py cover the real analyzers locally.
#   • Timing: calibration is shortened to 0.3 s, so the test takes
#     seconds, not 30 s.  The harness's session manager runs on a clock
#     the test advances, and hands it to its pipeline, so 6 s out of
#     view and a 15 s away take a few real frames and one away tick.
#     The stand-ins count the frames analysed, so a test knows the
#     pipeline has seen the scene it just set before moving the clock.
#   • Review dialog: replaced by a stand-in that records what it was
#     asked to show and returns "Skip", since a real modal would block.
#     The rating dialog likewise, answering with a scripted point, and
#     the rest-complete prompt answers "Start Next Block".  The test
#     alerts' away dialog and rest prompt likewise, answering the way
#     that would end a real block.
#     The sound player is stubbed too (conftest.silent_sound_player).
#
#   • Foreground window: acuity.system.foreground.create_foreground is
#     replaced by a provider that reports whatever window the test puts
#     in front, focus rules are saved to the settings as the Settings
#     tab saves them, and the session manager's FocusWatcher is given
#     the same clock, so a 30 s stretch off focus work takes one real
#     poll instead of 30 s.
#
# What it catches: PySide6 signal-wiring breaks between the pipeline
# thread and the session manager (calibration, a lost face, events),
# events that never reach the DB, pipeline signals connected again on
# each focus block (which would log every event twice from the second
# block on), and a lowered head or a lost face raising a distraction
# within the test's 1.5 s (ADR 0005).  For presence: a block sent away
# by a short absence, an away counted from the confirmation instead of
# the first absent frame, and a lost camera waiting for a confirmation
# it cannot get.  The pipeline's events are fatigue events now, which no
# stand-in scripts cheaply, so the second block emits the pipeline's
# event signal itself.  For the window tracker: polling outside FOCUS,
# window events that never reach the DB or the alerts, a title leaking
# into the reason or the log, a switched-off tracker still reading
# windows, and broken saved rules failing silently.  For test alerts: a
# test reaching the DB, where review and Insights would count it, and a
# test dialog's answer reaching the session.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import functools
import logging
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLineEdit, QPushButton

import acuity.core.alert_manager as alert_manager
import acuity.core.cv_pipeline as cv_pipeline
import acuity.core.session_manager as session_manager
import acuity.db.database as database
from acuity.core.calibration import CalibrationRunner
from acuity.core.camera import CameraManager
from acuity.core.face_mesh import FaceResult
from acuity.core.focus_watcher import FocusWatcher
from acuity.core.pose_tracker import PoseResult
from acuity.core.session_manager import SessionManager, SessionState
from acuity.db import queries
from acuity.system import camera, foreground
from acuity.system.foreground import ForegroundInfo, ForegroundProvider
from acuity.ui import main_window
from acuity.ui.tabs.settings_tab import SettingsTab
from acuity.ui.widgets import alert_tester
from acuity.ui.widgets.alert_tester import AlertTester
from acuity.utils.config import ConfigManager
from acuity.utils.constants import (
    ALERT_SOUND_ONLY,
    EVENT_AWAY,
    EVENT_DISTRACTION_WINDOW,
    EVENT_FATIGUE,
    SESSION_MODE_FLUID,
    WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S,
    WINDOW_RETURN_GRACE_S,
)

_WAIT_MS = 10_000


class _Scene:
    """What the stand-in analyzers report; the test flips it mid-run."""

    def __init__(self) -> None:
        self.head_pitch = 0.0  # degrees from the screen, both readings; negative looks down
        self.face_hidden = False  # True: the body is seen but not the face
        self.present = True  # False: no face and no body, so the user is away
        self.camera_unplugged = False  # True: the camera stops delivering frames
        self.frames = 0  # frames the pipeline has analysed


class _SyntheticSource:
    """A FrameSource of blank frames, recording its open/release."""

    def __init__(self, log: list[str], scene: _Scene) -> None:
        self._log = log
        self._scene = scene
        self._open = True
        log.append("open")

    def isOpened(self) -> bool:
        return self._open and not self._scene.camera_unplugged

    def read(self):
        if not self.isOpened():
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
        self._scene.frames += 1
        return FaceResult(
            ear_left=0.30,
            ear_right=0.30,
            ear_avg=0.30,
            mar=0.05,
            pitch=self._scene.head_pitch,
            yaw=0.0,
            roll=0.0,
            face_detected=self._scene.present and not self._scene.face_hidden,
            head_pitch=self._scene.head_pitch,
            head_yaw=0.0,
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
        return _SyntheticSource(source_log, scene)

    monkeypatch.setattr(camera, "open_source", open_source)
    monkeypatch.setattr(cv_pipeline, "FaceMeshAnalyzer", lambda: _FakeFaceMesh(scene))
    monkeypatch.setattr(cv_pipeline, "PoseAnalyzer", lambda: _FakePose(scene))
    monkeypatch.setattr(
        cv_pipeline, "CalibrationRunner", functools.partial(CalibrationRunner, duration_s=0.3)
    )

    # get_db() caches its path; give this test its own DB under tmp_path.
    monkeypatch.setattr(database, "_instance", None)
    db = database.get_db()
    db.connect()

    yield scene, source_log

    db.close()


@pytest.fixture()
def harness(stubs, clock):
    """A SessionManager on a fresh DB, fed by the synthetic source, on the test's clock."""
    scene, source_log = stubs
    sm = SessionManager(clock=clock)
    states: list[str] = []
    logged: list[str] = []
    sm.state_changed.connect(states.append)
    sm.event_logged.connect(logged.append)

    yield sm, scene, source_log, states, logged

    if sm.state != SessionState.IDLE:
        sm.end_session()
    sm._stop_all_timers()


def test_session_runs_end_to_end_through_the_real_pipeline(qtbot, desk, harness):
    """A stretch off focus work becomes exactly one DB event per episode,
    across two focus blocks that each get a fresh pipeline."""
    provider, clock = desk
    sm, _, source_log, states, logged = harness

    # ── Block 1: calibrate, focus, one event, rest ──────────────
    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    assert states[:2] == ["CALIBRATING", "FOCUS"]

    _wander_off_until_logged(qtbot, provider, clock, logged, 1)
    provider.window = _CODE
    qtbot.wait(300)  # a duplicate connection would deliver a second copy
    events = queries.get_events_for_session(sm.session_id)
    assert [(e.event_type, e.reason) for e in events] == [(EVENT_DISTRACTION_WINDOW, "firefox.exe")]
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

    _wander_off_until_logged(qtbot, provider, clock, logged, 2)
    # This block's pipeline is new, and so is its signal connection: a
    # connection made again on top would log the event twice.
    sm.pipeline.event_detected.emit(
        cv_pipeline.EventData(EVENT_FATIGUE, "microsleep", 1.6, time.time())
    )
    qtbot.wait(300)
    events = queries.get_events_for_session(sm.session_id)
    assert [e.event_type for e in events] == [
        EVENT_DISTRACTION_WINDOW,
        EVENT_DISTRACTION_WINDOW,
        EVENT_FATIGUE,
    ]
    assert len(logged) == 3
    assert events[1].block_id != first_block_id

    # ── End ─────────────────────────────────────────────────────
    session_id = sm.session_id
    sm.end_session()
    assert sm.state == SessionState.IDLE
    assert queries.get_session(session_id).end_time is not None
    assert source_log == ["open", "release", "open", "release"]


@pytest.mark.parametrize("posture", ["looking down at notes", "face out of frame, body in view"])
def test_looking_away_from_the_screen_raises_no_distraction(qtbot, harness, posture):
    """Reading and writing on paper look down, and the head-pose detector
    that timed it raised false alerts (ADR 0005).  Neither a lowered
    head nor a face that drops out of frame while the body stays in view
    raises a distraction now, and the block stays in focus."""
    sm, scene, _, _, logged = harness

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    if posture == "looking down at notes":
        scene.head_pitch = -60.0
    else:
        scene.face_hidden = True
    qtbot.wait(1500)  # about 45 frames through the real pipeline

    assert logged == []
    assert sm.state == SessionState.FOCUS


# ── Presence and away ───────────────────────────────────────────


def _frames_pass(qtbot, scene) -> None:
    """Wait until the pipeline has analysed a whole frame of the scene as it is now."""
    seen = scene.frames
    qtbot.waitUntil(lambda: scene.frames >= seen + 2, timeout=_WAIT_MS)


def _step_out(qtbot, scene) -> None:
    """Leave the camera's view: the next frame is the first absent one."""
    scene.present = False
    _frames_pass(qtbot, scene)


def _step_out_for(qtbot, scene, clock, seconds: float) -> None:
    """Stay out of view for this many seconds of the test's clock."""
    _step_out(qtbot, scene)
    clock.now += seconds
    _frames_pass(qtbot, scene)


def _leave_the_desk(qtbot, sm, scene, clock) -> None:
    """Stay out of view past the absence confirmation, until the block is away."""
    _step_out(qtbot, scene)
    clock.now += 6.0
    qtbot.waitUntil(lambda: sm.state == SessionState.AWAY, timeout=_WAIT_MS)


def test_a_block_goes_away_only_after_5_s_of_absence(qtbot, harness, clock):
    """One frame with nobody in it used to send a block away, and every
    logged Away started that way.  Now it takes 5 s of continuous
    absence, the camera stays on through them, and a shorter absence
    leaves nothing behind.  The away threshold (15 s) still counts from
    the first absent frame, so the Away event says how long the user was
    really gone, and the block's focus time stops where they left."""
    sm, scene, source_log, _, _ = harness
    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)

    _step_out_for(qtbot, scene, clock, 3.0)
    assert sm.state == SessionState.FOCUS
    scene.present = True  # back after 3 s
    _frames_pass(qtbot, scene)
    _step_out_for(qtbot, scene, clock, 3.0)  # 6 s gone in all, but not in a row
    assert sm.state == SessionState.FOCUS
    assert source_log == ["open"]  # the camera stayed on
    assert queries.get_events_for_session(sm.session_id) == []

    clock.now += 3.0  # this absence reaches 6 s
    qtbot.waitUntil(lambda: sm.state == SessionState.AWAY, timeout=_WAIT_MS)
    assert source_log == ["open", "release"]

    clock.now += 9.0  # 15 s since this absence's first frame
    session_id = sm.session_id
    qtbot.waitUntil(lambda: queries.get_events_for_session(session_id) != [], timeout=_WAIT_MS)
    [away] = queries.get_events_for_session(session_id)
    assert (away.event_type, away.duration) == (EVENT_AWAY, 15.0)

    sm.end_from_away()
    [block] = queries.get_blocks_for_session(session_id)
    assert block.duration == 3.0  # the first 3 s absence counted, the second did not


def test_losing_the_camera_goes_away_at_once(qtbot, harness, clock):
    """With no camera there is no telling whether anyone is at the desk,
    so there is nothing left to confirm: the block goes away at once,
    here 3 s into an absence, short of the 5 s a confirmation needs.
    The away still counts from that absence's first frame."""
    sm, scene, _, _, _ = harness
    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    _step_out_for(qtbot, scene, clock, 3.0)

    scene.camera_unplugged = True
    qtbot.waitUntil(lambda: sm.state == SessionState.AWAY, timeout=_WAIT_MS)

    clock.now += 12.0  # 15 s since the absence's first frame
    session_id = sm.session_id
    qtbot.waitUntil(lambda: queries.get_events_for_session(session_id) != [], timeout=_WAIT_MS)
    [away] = queries.get_events_for_session(session_id)
    assert (away.event_type, away.duration) == (EVENT_AWAY, 15.0)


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
    qtbot, monkeypatch, desk, silent_sound_player, review_events
):
    """Rating alerts is opt-in: with review_events on, the block's events
    are put to the user when the rest starts and again at session end
    (a skipped review comes back); with it off, the user is never asked."""
    provider, clock = desk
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
    _wander_off_until_logged(qtbot, provider, clock, logged, 1)

    sm.request_rest()
    qtbot.wait(100)  # the review opens one event-loop turn after REST
    sm.end_session()
    qtbot.wait(100)  # and the session-end review one turn after that

    if review_events:
        assert _FakeReviewDialog.requests == [
            ("Block 1 review.", [EVENT_DISTRACTION_WINDOW]),
            ("Session review.", [EVENT_DISTRACTION_WINDOW]),
        ]
    else:
        assert _FakeReviewDialog.requests == []


@pytest.fixture()
def rest_prompts(monkeypatch):
    """The rating and review dialogs, both stood in for, logging into one
    list so a test sees the order they opened in.  The rating answers
    with the next point the test scripts (None: Skip); the review skips.

    Yields (opened, answers).
    """
    opened: list[str] = []
    answers: list[int | None] = []

    class Rating:
        def __init__(self, parent=None) -> None:
            opened.append("rating")
            self._rating = answers.pop(0)

        def exec(self) -> QDialog.DialogCode:
            if self._rating is None:
                return QDialog.DialogCode.Rejected
            return QDialog.DialogCode.Accepted

        def rating(self) -> int | None:
            return self._rating

    class Review:
        def __init__(self, events, status, parent=None) -> None:
            opened.append(status)

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Rejected

        def labels(self) -> dict[int, str]:
            return {}

    monkeypatch.setattr(main_window, "SleepinessRatingDialog", Rating)
    monkeypatch.setattr(main_window, "EventReviewDialog", Review)
    return opened, answers


def _window_in_session(qtbot, monkeypatch):
    """A real MainWindow with a session in its first focus block."""
    window = main_window.MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(window._focus_tab, "show_rest_complete_dialog", lambda: True)
    sm = window._session_mgr
    logged: list[str] = []
    sm.event_logged.connect(logged.append)
    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    return sm, logged


def test_the_sleepiness_rating_comes_first_and_is_saved_with_its_block(
    qtbot, monkeypatch, desk, silent_sound_player, rest_prompts
):
    """The rating is the fatigue model's reference, so it must describe
    the right block: the one just finished at a rest, and the last one at
    session end, which has no rest.  It opens before the event review,
    so going over the alerts does not colour how sleepy the user says
    they were."""
    provider, clock = desk
    opened, answers = rest_prompts
    answers.extend([4, 8])
    ConfigManager().set("ask_sleepiness_rating", True)
    ConfigManager().set("review_events", True)
    sm, logged = _window_in_session(qtbot, monkeypatch)
    _wander_off_until_logged(qtbot, provider, clock, logged, 1)  # something to review

    sm.request_rest()
    qtbot.wait(100)  # the rest prompts open one event-loop turn after REST
    sm.skip_rest()  # the rest-complete stand-in starts the next block
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    session_id = sm.session_id
    sm.end_session()
    qtbot.wait(100)  # and the session-end prompts one turn after that

    assert opened == ["rating", "Block 1 review.", "rating", "Session review."]
    first, second = queries.get_blocks_for_session(session_id)
    ratings = queries.get_sleepiness_ratings_for_session(session_id)
    assert [(r.block_id, r.rating) for r in ratings] == [
        (first.block_id, 4),
        (second.block_id, 8),
    ]


def test_with_the_rating_off_the_rests_never_ask_it(
    qtbot, monkeypatch, desk, silent_sound_player, rest_prompts
):
    """The rating is opt-in: with it off, the review still opens at the
    rest and at session end, and no sleepiness prompt comes before it."""
    provider, clock = desk
    opened, _ = rest_prompts
    ConfigManager().set("review_events", True)
    sm, logged = _window_in_session(qtbot, monkeypatch)
    _wander_off_until_logged(qtbot, provider, clock, logged, 1)

    sm.request_rest()
    qtbot.wait(100)
    session_id = sm.session_id
    sm.end_session()
    qtbot.wait(100)

    assert opened == ["Block 1 review.", "Session review."]
    assert queries.get_sleepiness_ratings_for_session(session_id) == []


def test_a_block_asked_about_at_its_rest_is_not_asked_again_at_session_end(
    qtbot, monkeypatch, desk, silent_sound_player, rest_prompts
):
    """Ending the session during a rest leaves no new block to rate: the
    block was already asked about when the rest began.  A Skip there is
    the user's answer too, so nothing is stored and nothing re-asked."""
    opened, answers = rest_prompts
    answers.append(None)
    ConfigManager().set("ask_sleepiness_rating", True)
    sm, _ = _window_in_session(qtbot, monkeypatch)

    sm.request_rest()
    qtbot.wait(100)
    session_id = sm.session_id
    sm.end_session()
    qtbot.wait(100)

    assert opened == ["rating"]
    assert queries.get_sleepiness_ratings_for_session(session_id) == []


# ── Test alerts ─────────────────────────────────────────────────


def test_test_alerts_store_nothing_and_leave_the_session_alone(
    qtbot, monkeypatch, desk, silent_sound_player
):
    """A test alert has no detector behind it, so it must never reach the
    database, where event review and Insights would count it.  Fired
    before a session it starts none.  Fired mid-block, with each dialog
    answered the way that ends a real block (End Session, Take Rest), it
    changes nothing: the block stays in focus and its timer ticks on.
    Fluid mode, so both fatigue tests ask about a rest."""
    opened: list[str] = []

    class Away:
        def __init__(self, parent=None) -> None:
            opened.append("away dialog")

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Rejected  # End Session

    class RestPrompt:
        def __init__(self, rest_duration_s, parent=None) -> None:
            opened.append("rest prompt")

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Accepted  # Take Rest

    monkeypatch.setattr(alert_tester, "AwayDialog", Away)
    monkeypatch.setattr(alert_tester, "FatigueRestDialog", RestPrompt)
    ConfigManager().set("session_mode", SESSION_MODE_FLUID)
    window = main_window.MainWindow()
    qtbot.addWidget(window)
    sm = window._session_mgr
    entries = window._settings_tab.findChild(AlertTester).findChildren(QPushButton)

    def fire_every_test_alert() -> None:
        for button in entries:
            qtbot.mouseClick(button, Qt.MouseButton.LeftButton)

    fire_every_test_alert()
    assert sm.state == SessionState.IDLE
    assert queries.get_session_count() == 0

    sm.start_session()
    try:
        qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
        states: list[str] = []
        logged: list[str] = []
        sm.state_changed.connect(states.append)
        sm.event_logged.connect(logged.append)
        fire_every_test_alert()

        assert (states, logged) == ([], [])
        with qtbot.waitSignal(sm.focus_tick, timeout=2_500):
            pass
        assert sm.state == SessionState.FOCUS
    finally:
        # A pipeline thread still running at exit aborts the test run.
        sm.end_session()
    assert queries.get_event_count() == 0
    assert opened == ["rest prompt", "rest prompt", "away dialog"] * 2
    # Through the real alert manager: with the default styles, the two
    # fatigue tests play the fatigue sound, each time round.
    plays = [c.args[0] for c in window._alert_mgr.sound_player.play.call_args_list]
    assert plays == ["fatigue", "fatigue"] * 2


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
def clock() -> _Clock:
    """One clock for the desk: the harness's session manager and its
    pipeline read it, and so does the window tracker wherever the desk
    fixture is in use."""
    return _Clock()


@pytest.fixture()
def desk(monkeypatch, stubs, clock):
    """The window tracker's view of the desk: what is in front, the clock.

    Settings turn window tracking on with one rule naming code.exe, and
    the session manager's watcher gets the fake clock; everything else
    about the watcher is the real one.
    Yields (provider, clock).
    """
    provider = _FakeForeground()
    cfg = ConfigManager()
    cfg.set("focus_windows_enabled", True)
    cfg.set_json("focus_rules", [{"kind": "app", "pattern": "code.exe"}])
    monkeypatch.setattr(foreground, "create_foreground", lambda: provider)
    monkeypatch.setattr(
        session_manager, "FocusWatcher", functools.partial(FocusWatcher, clock=clock)
    )
    return provider, clock


def _wander_off_until_logged(
    qtbot, provider, clock, logged: list[str], count: int, window: ForegroundInfo = _BROWSER
) -> None:
    """Bring *window* to the front past the threshold, until the count-th event."""
    provider.window = window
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


def _next_check(qtbot, provider) -> None:
    """Wait until the watcher has looked at the window in front again."""
    polls = provider.polls
    qtbot.waitUntil(lambda: provider.polls > polls, timeout=_WAIT_MS)


def _come_back_to_work(qtbot, provider, clock) -> None:
    """Return to the editor long enough to end the episode."""
    provider.window = _CODE
    _next_check(qtbot, provider)
    clock.now += WINDOW_RETURN_GRACE_S + 1.0
    _next_check(qtbot, provider)


_VIDEO = ForegroundInfo(app="chrome.exe", title="Funny cats - YouTube - Google Chrome")


def test_a_known_distraction_and_an_unclassified_window_both_count(qtbot, desk, harness, caplog):
    """Chrome is work except YouTube: a YouTube tab is a distraction
    even though Chrome is a focus app, and a window no rule names still
    counts against focus, as in v0.1.  Each is one event named by its
    app.  The log tells the two apart ("unclassified") without naming
    the site, which is part of a title."""
    provider, clock = desk
    sm, _, _, _, logged = harness
    cfg = ConfigManager()
    cfg.set_json(
        "focus_rules",
        [{"kind": "app", "pattern": "code.exe"}, {"kind": "app", "pattern": "chrome.exe"}],
    )
    cfg.set_json("distraction_rules", [{"kind": "site", "pattern": "YouTube"}])

    with caplog.at_level(logging.DEBUG, logger="acuity.core.focus_watcher"):
        sm.start_session()
        qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
        _wander_off_until_logged(qtbot, provider, clock, logged, 1, window=_VIDEO)
        known = caplog.text
        _come_back_to_work(qtbot, provider, clock)
        caplog.clear()
        _wander_off_until_logged(qtbot, provider, clock, logged, 2)
        unclassified = caplog.text
        sm.end_session()

    events = queries.get_events_for_session(sm.session_id)
    assert [(e.event_type, e.reason) for e in events] == [
        (EVENT_DISTRACTION_WINDOW, "chrome.exe"),
        (EVENT_DISTRACTION_WINDOW, "firefox.exe"),
    ]
    assert "Foreground state: unfocused." in known
    assert "unclassified" not in known
    assert "Foreground state: unfocused, unclassified." in unclassified
    assert "YouTube" not in known + unclassified


def test_a_rule_made_in_settings_mid_block_applies_at_the_next_check(
    qtbot, monkeypatch, desk, harness
):
    """The user opens Settings during an episode and names the browser
    as focus work: from the watcher's next check it counts as focus, so
    no alert fires, and the block need not end for the rule to apply."""
    provider, clock = desk
    sm, _, _, _, logged = harness
    monkeypatch.setattr(CameraManager, "list_devices", staticmethod(lambda: []))
    settings = SettingsTab(MagicMock())
    qtbot.addWidget(settings)

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    provider.window = _BROWSER
    _next_check(qtbot, provider)  # the episode starts

    pattern = settings.findChild(QLineEdit, "settingsRulePatternEdit")
    qtbot.keyClicks(pattern, "firefox.exe")  # an app rule on the focus list
    qtbot.keyClick(pattern, Qt.Key.Key_Return)
    _next_check(qtbot, provider)
    clock.now += WINDOW_DISTRACTION_THRESHOLD_DEFAULT_S + 1.0
    _next_check(qtbot, provider)
    _next_check(qtbot, provider)

    assert logged == []
    assert (sm.state, sm.block_number) == (SessionState.FOCUS, 1)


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
    provider, clock = desk
    sm, scene, _, _, _ = harness

    sm.start_session()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    _assert_polling(qtbot, provider)

    sm.pause()
    _assert_not_polling(qtbot, provider)
    sm.resume()
    _assert_polling(qtbot, provider)

    _leave_the_desk(qtbot, sm, scene, clock)
    _assert_not_polling(qtbot, provider)
    scene.present = True
    sm.continue_from_away()
    qtbot.waitUntil(lambda: sm.state == SessionState.FOCUS, timeout=_WAIT_MS)
    _assert_polling(qtbot, provider)

    sm.request_rest()
    _assert_not_polling(qtbot, provider)


def test_a_window_event_alerts_like_any_other(qtbot, desk, silent_sound_player):
    """A window distraction is a distraction: through the real MainWindow
    it plays the distraction alert the user chose."""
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
