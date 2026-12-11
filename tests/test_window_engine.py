# Tests for the window-distraction engine.
# ─────────────────────────────────────────────────────────────────
# Scripted ForegroundState timelines, sampled with regular and
# irregular `now` steps.  The engine takes time as an argument, so no
# clock is mocked.  Expected fire times are worked by hand from the
# timeline: unfocused time counts toward the threshold, focus and
# neutral time do not.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import random

import pytest

from acuity.core.focus_rules import FocusRule, classify
from acuity.core.foreground_state import ForegroundState
from acuity.core.window_engine import WindowDistractionEngine
from acuity.system.foreground import ForegroundInfo
from acuity.utils.constants import EVENT_DISTRACTION_WINDOW

F = ForegroundState.FOCUS
U = ForegroundState.UNFOCUSED
N = ForegroundState.NEUTRAL
X = ForegroundState.UNKNOWN


def _run(timeline, times, app="chrome.exe", engine=None):
    """Feed *timeline* sampled at *times*; return [(now, event), ...].

    *timeline* is a list of (start_s, state) segments in order; each
    state holds until the next segment starts.
    """
    engine = engine or WindowDistractionEngine()
    fired = []
    for now in times:
        state = [s for start, s in timeline if start <= now][-1]
        event = engine.update(state, now, app=app)
        if event is not None:
            fired.append((now, event))
    return fired


def _every_second(end_s):
    return [float(t) for t in range(end_s + 1)]


def _irregular(end_s, seed):
    """Poll times with gaps of 0.1–2.5 s, the jitter a busy GUI thread gives."""
    rng = random.Random(seed)
    t, times = 0.0, []
    while t <= end_s:
        times.append(t)
        t += rng.uniform(0.1, _MAX_GAP_S)
    return times


def test_fires_once_after_thirty_seconds_unfocused():
    """The default threshold: 30 s off focus work raises one alert, not one per poll."""
    fired = _run([(0, U)], _every_second(120))
    assert [now for now, _ in fired] == [30.0]
    event = fired[0][1]
    assert event.event_type == EVENT_DISTRACTION_WINDOW
    assert event.duration == pytest.approx(30.0)


def test_short_unfocused_stretch_does_not_fire():
    """29 s away and back for good is under the threshold."""
    assert _run([(0, U), (29, F)], _every_second(120)) == []


def test_one_second_peek_back_does_not_end_the_episode():
    """Glancing at the editor mid-video must not restart the 30 s count.

    Unfocused 0–20 s and 21 s on: the 1 s peek pauses the count, so
    30 s of unfocused time is reached at 31 s.
    """
    fired = _run([(0, U), (20, F), (21, U)], _every_second(120))
    assert [now for now, _ in fired] == [31.0]


def test_peek_back_after_firing_does_not_allow_a_second_alert():
    """One sustained distraction is one alert, even with a glance back in it."""
    fired = _run([(0, U), (40, F), (41, U)], _every_second(120))
    assert [now for now, _ in fired] == [30.0]


def test_three_second_return_ends_the_episode():
    """Back at work for 3 s closes the episode; the next distraction alerts again.

    Fires at 30 s; focus 35–38 s ends it; unfocused again from 38 s
    reaches 30 s at 68 s.
    """
    fired = _run([(0, U), (35, F), (38, U)], _every_second(120))
    assert [now for now, _ in fired] == [30.0, 68.0]


def test_three_second_return_before_firing_resets_the_count():
    """A real return to work wipes the unfocused time already counted."""
    fired = _run([(0, U), (20, F), (23, U)], _every_second(120))
    assert [now for now, _ in fired] == [53.0]


def test_neutral_time_does_not_advance_the_episode():
    """Sitting on the lock screen is not time spent distracted.

    Unfocused 0–20 s, neutral 20–80 s, unfocused again: 30 s of
    unfocused time is reached at 90 s.
    """
    fired = _run([(0, U), (20, N), (80, U)], _every_second(150))
    assert [now for now, _ in fired] == [90.0]


def test_neutral_time_does_not_end_the_episode():
    """Alt+Tab or a locked screen mid-distraction must not re-arm the alert."""
    fired = _run([(0, U), (31, N), (100, U)], _every_second(200))
    assert [now for now, _ in fired] == [30.0]


def test_neutral_interrupts_a_return_in_progress():
    """A return must hold 3 s in a row; a lock-screen break restarts it.

    Fires at 30 s.  Focus 40-42 s, neutral 42-60 s, focus 60-61 s, then
    unfocused again: focus never held 3 s in a row, so the episode is
    still open and does not alert a second time.
    """
    timeline = [(0, U), (40, F), (42, N), (60, F), (61, U)]
    assert [now for now, _ in _run(timeline, _every_second(150))] == [30.0]


def test_neutral_alone_never_starts_an_episode():
    """Time on the desktop or in Acuity is never a window distraction."""
    assert _run([(0, N)], _every_second(300)) == []


def test_unknown_drops_the_episode():
    """Rules removed mid-episode turn the feature off; nothing carries over.

    Unfocused 0–20 s, unknown 20–25 s, unfocused again from 25 s: the
    count starts over and fires at 55 s.
    """
    fired = _run([(0, U), (20, X), (25, U)], _every_second(120))
    assert [now for now, _ in fired] == [55.0]


_MIXED_TIMELINE = [
    (0, U),  # fires once 30 s of unfocused time is reached (t=30)
    (40, F),  # 5 s back at work: the episode ends
    (45, U),  # new episode: 15 s
    (60, F),  # 1 s peek, under the grace: the episode goes on
    (61, U),  # 15 s more: fires at t=76
    (80, N),
    (100, F),
]


_MAX_GAP_S = 2.5


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_irregular_polling_gives_the_same_alerts_as_regular(seed):
    """Detection must not depend on how evenly the GUI timer ticks.

    Same timeline, same number of alerts.  Each state change is seen up
    to one poll gap late, so each alert may move by at most one gap per
    change in its episode, plus one for the poll that sees the
    crossing.  The first alert has no change before it: [30, 30 + gap].
    The second sees its start and the peek's end late (later) and the
    peek's start late (earlier): [76 - gap, 76 + 3 gaps].  An engine
    that counted polls instead of seconds would fire the first one near
    39 s at this jitter's 1.3 s mean gap.
    """
    regular = [now for now, _ in _run(_MIXED_TIMELINE, _every_second(130))]
    irregular = [now for now, _ in _run(_MIXED_TIMELINE, _irregular(130, seed))]
    assert regular == [30.0, 76.0]
    assert len(irregular) == 2
    first, second = irregular
    assert 30.0 <= first <= 30.0 + _MAX_GAP_S
    assert 76.0 - _MAX_GAP_S <= second <= 76.0 + 3 * _MAX_GAP_S


def test_irregular_polling_reports_the_true_unfocused_duration():
    """The stored duration is unfocused seconds, whatever the poll gaps."""
    times = [0.0, 0.4, 7.9, 8.0, 19.5, 26.0, 31.7]
    fired = _run([(0, U)], times)
    assert [(now, round(e.duration, 1)) for now, e in fired] == [(31.7, 31.7)]


def test_reason_is_the_app_in_front_when_it_fires():
    """The alert names the app the user drifted to."""
    engine = WindowDistractionEngine()
    engine.update(U, 0.0, app="discord.exe")
    engine.update(U, 20.0, app="chrome.exe")
    event = engine.update(U, 30.0, app="chrome.exe")
    assert event is not None
    assert event.reason == "chrome.exe"


def test_window_title_never_reaches_the_event_reason():
    """Titles are private (a chat partner, a page): only the app basename is stored."""
    rules = [FocusRule("app", "code.exe")]
    secret = ForegroundInfo(app="chrome.exe", title="Messages with Jamie Doe - private")
    engine = WindowDistractionEngine()
    events = []
    for now in _every_second(40):
        state = classify(secret, rules)
        event = engine.update(state, float(now), app=secret.app)
        if event is not None:
            events.append(event)
    assert len(events) == 1
    assert events[0].reason == "chrome.exe"
    assert "Jamie" not in events[0].reason
    assert "Messages" not in events[0].reason


@pytest.mark.parametrize(("asked", "used"), [(5, 10), (60, 60), (1000, 300)])
def test_threshold_is_clamped_to_the_settings_range(asked, used):
    """The threshold stays within the 10–300 s range Settings offers."""
    engine = WindowDistractionEngine(threshold_s=asked)
    fired = _run([(0, U)], _every_second(400), engine=engine)
    assert [now for now, _ in fired] == [float(used)]
