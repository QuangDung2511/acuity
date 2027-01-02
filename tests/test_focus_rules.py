# Tests for the focus-rule classifier.
# ─────────────────────────────────────────────────────────────────
# Pure logic: ForegroundInfo values in, ForegroundState out.  The
# window names below are the ones Windows reports for each case.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import pytest

from acuity.core.focus_rules import (
    Rule,
    classify,
    rules_from_data,
    rules_to_data,
    site_name,
    site_rule,
)
from acuity.core.foreground_state import ForegroundState
from acuity.system.foreground import ForegroundInfo

_EDITOR = ForegroundInfo(app="code.exe", title="main.py - acuity - Visual Studio Code")
_VIDEO = ForegroundInfo(app="chrome.exe", title="Funny cats - YouTube - Google Chrome")
_RULES = [Rule("app", "code.exe"), Rule("site", r"overleaf")]


def test_app_rule_marks_its_app_as_focus():
    """The common rule: "my editor is focus work"."""
    assert classify(_EDITOR, _RULES).state is ForegroundState.FOCUS


def test_window_no_rule_covers_is_unfocused():
    """Anything the rules don't name is time away from focus work."""
    assert classify(_VIDEO, _RULES).state is ForegroundState.UNFOCUSED


def test_site_rule_marks_matching_browser_tab_as_focus():
    """A site rule picks one tab out of a browser the app rule can't split."""
    paper = ForegroundInfo(app="chrome.exe", title="Thesis - Online LaTeX Editor Overleaf")
    assert classify(paper, _RULES).state is ForegroundState.FOCUS


def test_hand_written_site_regex_is_searched_anywhere_in_the_title():
    """v0.1 users wrote fragments or patterns, not whole titles, and
    their regexes keep working."""
    rules = [Rule("site", r"^jira|confluence$")]
    assert (
        classify(ForegroundInfo("msedge.exe", "JIRA board"), rules).state is ForegroundState.FOCUS
    )
    assert classify(ForegroundInfo("msedge.exe", "wiki Confluence"), rules).state is (
        ForegroundState.FOCUS
    )
    assert classify(ForegroundInfo("msedge.exe", "a jira page"), rules).state is (
        ForegroundState.UNFOCUSED
    )


def test_app_rule_does_not_match_another_app_containing_its_name():
    """`code.exe` names one program; it must not swallow `vscode.exe`-like names."""
    other = ForegroundInfo(app="xcode.exe", title="")
    assert classify(other, [Rule("app", "code.exe")]).state is ForegroundState.UNFOCUSED


@pytest.mark.parametrize(
    ("rule", "info"),
    [
        (Rule("app", "Code.EXE"), ForegroundInfo("code.exe", "x")),
        (Rule("app", "code.exe"), ForegroundInfo("CODE.EXE", "x")),
        (Rule("site", "OVERLEAF"), ForegroundInfo("chrome.exe", "overleaf")),
        (Rule("site", "overleaf"), ForegroundInfo("CHROME.EXE", "OverLeaf")),
    ],
)
def test_matching_ignores_case(rule, info):
    """Windows file names ignore case, and users don't type titles exactly."""
    assert classify(info, [rule]).state is ForegroundState.FOCUS


def test_no_rule_matches_an_unnamed_process():
    """The adapter reports app "" when Windows won't name the process.
    No app rule names it, and it is not a browser, so no site rule does."""
    unnamed = ForegroundInfo(app="", title="Some window")
    for rule in (Rule("app", "code.exe"), Rule("app", ""), Rule("site", "some")):
        assert classify(unnamed, [rule]).unclassified


@pytest.mark.parametrize(
    "info",
    [
        pytest.param(None, id="no-foreground-window"),
        pytest.param(ForegroundInfo("lockapp.exe", "Windows Default Lock Screen"), id="lock"),
        pytest.param(ForegroundInfo("logonui.exe", ""), id="logon"),
        pytest.param(ForegroundInfo("explorer.exe", ""), id="desktop-or-taskbar"),
        pytest.param(ForegroundInfo("explorer.exe", "Program Manager"), id="desktop"),
        pytest.param(ForegroundInfo("explorer.exe", "Task Switching"), id="alt-tab"),
        pytest.param(ForegroundInfo("explorer.exe", "Task View"), id="win-tab"),
        pytest.param(ForegroundInfo("startmenuexperiencehost.exe", "Start"), id="start"),
        pytest.param(ForegroundInfo("searchhost.exe", "Search"), id="search"),
        pytest.param(ForegroundInfo("acuity.exe", "Acuity"), id="acuity-itself"),
    ],
)
def test_neutral_windows(info):
    """Passing through the shell or Acuity is neither focus nor distraction."""
    assert classify(info, _RULES).state is ForegroundState.NEUTRAL


def test_acuity_run_from_source_is_neutral_when_caller_names_its_app():
    """Run from source, Acuity's window belongs to the Python interpreter."""
    own = ForegroundInfo("python.exe", "Acuity")
    assert classify(own, _RULES, own_app="python.exe").state is ForegroundState.NEUTRAL
    assert classify(own, _RULES).state is ForegroundState.UNFOCUSED


def test_file_explorer_window_is_not_neutral():
    """Only the shell's own surfaces are neutral, not a folder the user browses."""
    folder = ForegroundInfo("explorer.exe", "Downloads")
    assert classify(folder, _RULES).state is ForegroundState.UNFOCUSED


def test_neutral_shell_wins_over_a_matching_rule():
    """A site rule like ".*" must not turn the lock screen into focus work."""
    assert classify(None, [Rule("site", ".*")]).state is ForegroundState.NEUTRAL


@pytest.mark.parametrize("info", [_EDITOR, _VIDEO, None])
def test_no_rules_means_unknown(info):
    """With no rules the feature is off: no verdict, so no window alert."""
    assert classify(info, []).state is ForegroundState.UNKNOWN


def test_rule_rejects_an_unknown_kind():
    """A typo in saved config must fail loudly, not silently match nothing."""
    with pytest.raises(ValueError, match="kind"):
        Rule("exe", "code.exe")


def test_rule_rejects_an_invalid_site_regex():
    """A broken pattern is reported when the rule is made, not on every poll."""
    with pytest.raises(ValueError, match="regex"):
        Rule("site", "(unclosed")


# ── Two lists ─────────────────────────────────────────────────────

_STEAM = ForegroundInfo(app="steam.exe", title="Steam")


def test_a_distraction_rule_names_a_known_distraction():
    """Steam marked a distraction counts against focus like any other
    unfocused window, but it is not unclassified: Acuity was told."""
    verdict = classify(_STEAM, [Rule("app", "code.exe")], [Rule("app", "steam.exe")])
    assert verdict.state is ForegroundState.UNFOCUSED
    assert not verdict.unclassified


def test_a_window_no_rule_names_is_unfocused_and_unclassified():
    """v0.2 must not loosen v0.1: a window nobody classified still counts
    against focus, and the verdict says Acuity was never told about it."""
    verdict = classify(_STEAM, [Rule("app", "code.exe")], [Rule("app", "discord.exe")])
    assert verdict.state is ForegroundState.UNFOCUSED
    assert verdict.unclassified


# ── Which rule wins ───────────────────────────────────────────────

_CHROME_VIDEO = ForegroundInfo("chrome.exe", "Funny cats - YouTube - Google Chrome")
_CHROME_LECTURE = ForegroundInfo("chrome.exe", "Lecture 3 - YouTube - Google Chrome")
_CHROME_PAPER = ForegroundInfo(
    "chrome.exe", "Thesis - Online LaTeX Editor Overleaf - Google Chrome"
)


@pytest.mark.parametrize(
    ("info", "focus", "distraction", "expected"),
    [
        pytest.param(
            _CHROME_VIDEO,
            [Rule("app", "chrome.exe")],
            [Rule("site", "YouTube")],
            ForegroundState.UNFOCUSED,
            id="site-distraction-beats-app-focus",  # "Chrome is work, except YouTube"
        ),
        pytest.param(
            _CHROME_LECTURE,
            [Rule("site", "Lecture")],
            [Rule("site", "YouTube")],
            ForegroundState.FOCUS,
            id="between-sites-focus-wins",  # no false alert on a lecture video
        ),
        pytest.param(
            _CHROME_PAPER,
            [Rule("site", "Overleaf")],
            [Rule("app", "chrome.exe")],
            ForegroundState.FOCUS,
            id="site-focus-beats-app-distraction",
        ),
        pytest.param(
            ForegroundInfo("code.exe", "main.py - Visual Studio Code"),
            [Rule("app", "code.exe")],
            [Rule("app", "CODE.EXE")],
            ForegroundState.FOCUS,
            id="between-apps-focus-wins",
        ),
        pytest.param(
            _CHROME_VIDEO,
            [Rule("site", "Overleaf")],
            [Rule("app", "chrome.exe")],
            ForegroundState.UNFOCUSED,
            id="app-distraction-where-no-site-rule-matches",
        ),
    ],
)
def test_which_rule_wins(info, focus, distraction, expected):
    """A site rule beats an app rule for the same window, and between
    two rules of the same kind focus wins: the browser can be work while
    one site in it is not, and a lecture video is not a false alert."""
    verdict = classify(info, focus, distraction)
    assert verdict.state is expected
    assert not verdict.unclassified


def test_distraction_rules_alone_never_turn_tracking_on():
    """Without a focus rule there is nothing to be off-task from, so
    a list of distractions alone never starts watching windows."""
    verdict = classify(_STEAM, [], [Rule("app", "steam.exe")])
    assert verdict.state is ForegroundState.UNKNOWN


def test_neutral_windows_stay_neutral_whatever_the_distraction_rules_say():
    """A broad distraction rule must not turn passing through the shell
    into distraction time."""
    desktop = ForegroundInfo("explorer.exe", "Program Manager")
    verdict = classify(desktop, [Rule("app", "code.exe")], [Rule("app", "explorer.exe")])
    assert verdict.state is ForegroundState.NEUTRAL


# ── Site rules ────────────────────────────────────────────────────


def test_site_rules_ignore_windows_that_are_not_browsers():
    """Editing youtube_client.py is work: a "YouTube" distraction site
    rule must not beat the editor's focus rule because the file name
    happens to be in its title."""
    editor = ForegroundInfo("code.exe", "youtube_client.py - acuity - Visual Studio Code")
    verdict = classify(editor, [Rule("app", "code.exe")], [Rule("site", "youtube")])
    assert verdict.state is ForegroundState.FOCUS


@pytest.mark.parametrize(
    "app",
    ["chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe", "arc.exe"],
)
def test_site_rules_match_every_listed_browser(app):
    """Chrome, Edge, Firefox, Brave, Opera, Vivaldi and Arc each show the
    front tab's title, so a site rule works in whichever one is used."""
    tab = ForegroundInfo(app, "Thesis - Online LaTeX Editor Overleaf")
    assert classify(tab, [Rule("site", "Overleaf")]).state is ForegroundState.FOCUS


def test_v01_title_rules_carry_over_as_site_rules():
    """A v0.1 user's saved title rules keep working on websites after
    the upgrade, without setting Acuity up again."""
    saved = [{"kind": "app", "pattern": "code.exe"}, {"kind": "title", "pattern": "overleaf"}]
    rules = rules_from_data(saved)
    assert rules == [Rule("app", "code.exe"), Rule("site", "overleaf")]
    assert rules_to_data(rules) == [
        {"kind": "app", "pattern": "code.exe"},
        {"kind": "site", "pattern": "overleaf"},
    ]


def test_typed_site_text_matches_literally():
    """The dot in "cppreference.com" is a dot, not "any character": the
    rule must not catch a title that merely looks like it."""
    rule = site_rule("cppreference.com")
    assert rule.kind == "site"
    real = ForegroundInfo("firefox.exe", "std::vector - cppreference.com — Mozilla Firefox")
    lookalike = ForegroundInfo("firefox.exe", "cppreferenceXcom — Mozilla Firefox")
    assert classify(real, [rule]).state is ForegroundState.FOCUS
    assert classify(lookalike, [rule]).unclassified


def test_typed_site_text_with_regex_characters_is_a_valid_rule():
    """Text like "C++ (draft)" is what the user sees in a tab; it must
    save as a rule that matches it, not fail as a broken regex."""
    rule = site_rule("C++ (draft)")
    tab = ForegroundInfo("chrome.exe", "Notes on C++ (draft) - Google Docs - Google Chrome")
    assert classify(tab, [rule]).state is ForegroundState.FOCUS


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param("(private chat with Sam", id="unclosed"),
        # Python's own regex errors quote these parts of the pattern.
        pytest.param("(?P<chat with Sam>x)", id="group-name"),
        pytest.param("(?P=Sam)", id="group-reference"),
    ],
)
def test_a_broken_saved_rule_is_reported_without_quoting_its_pattern(pattern):
    """A pattern may be part of a window title, which must not reach the
    log or the screen through an error message."""
    with pytest.raises(ValueError) as caught:
        rules_from_data([{"kind": "title", "pattern": pattern}])
    assert "Sam" not in str(caught.value)


# ── The site's name ───────────────────────────────────────────────
# Titles as each browser shows them on Windows; the site puts its own
# name last, and the browser adds its name (Edge: a profile name too).


@pytest.mark.parametrize(
    ("title", "site"),
    [
        pytest.param(
            "Chapter 3 - Online LaTeX Editor Overleaf - Google Chrome",
            "Online LaTeX Editor Overleaf",
            id="chrome",
        ),
        pytest.param(
            "(3) lofi beats to study to - YouTube - Google Chrome", "YouTube", id="chrome-unread"
        ),
        pytest.param(
            "How to rebase a branch - Stack Overflow - Work - Microsoft\u200b Edge",
            "Stack Overflow",
            id="edge-profile",
        ),
        pytest.param(
            "Inbox (12) - Outlook and 4 more pages - Personal - Microsoft\u200b Edge",
            "Outlook",
            id="edge-profile-more-pages",
        ),
        pytest.param("Bing - Profile 1 - Microsoft Edge", "Bing", id="edge-plain-space"),
        pytest.param(
            "std::vector - cppreference.com — Mozilla Firefox", "cppreference.com", id="firefox"
        ),
        pytest.param(
            "std::vector - cppreference.com — Mozilla Firefox Private Browsing",
            "cppreference.com",
            id="firefox-private",
        ),
        pytest.param("Pull requests · someone/acuity · GitHub - Brave", "GitHub", id="brave"),
        pytest.param("(20+) Facebook - Opera", "Facebook", id="opera-unread"),
        pytest.param("Week 3 | Moodle - Vivaldi", "Moodle", id="vivaldi"),
        pytest.param("Lecture 3 - YouTube - Arc", "YouTube", id="arc-with-tail"),
        pytest.param("Lecture 3 - YouTube", "YouTube", id="arc-without-tail"),
        pytest.param("New Tab - Google Chrome", "New Tab", id="one-part"),
        pytest.param(
            "Pricing - Cutting Edge - Google Chrome", "Cutting Edge", id="chrome-site-named-edge"
        ),
    ],
)
def test_site_name_is_the_sites_own_part_of_a_browser_title(title, site):
    """The bar, the picker and the rest list name a browser window by its
    site ("YouTube", not "chrome.exe"), so the browser's own name, the
    profile and any unread count must not be taken for the site."""
    assert site_name(title) == site


def test_the_verdict_names_the_site_of_a_browser_window_only():
    """The site name is what the user would mark; an editor has none."""
    rules = [Rule("app", "code.exe")]
    assert classify(_CHROME_VIDEO, rules).site == "YouTube"
    assert classify(_EDITOR, rules).site is None
