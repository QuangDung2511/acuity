# Tests for the focus-rule classifier.
# ─────────────────────────────────────────────────────────────────
# Pure logic: ForegroundInfo values in, ForegroundState out.  The
# window names below are the ones Windows reports for each case.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import pytest

from acuity.core.focus_rules import FocusRule, classify
from acuity.core.foreground_state import ForegroundState
from acuity.system.foreground import ForegroundInfo

_EDITOR = ForegroundInfo(app="code.exe", title="main.py - acuity - Visual Studio Code")
_VIDEO = ForegroundInfo(app="chrome.exe", title="Funny cats - YouTube - Google Chrome")
_RULES = [FocusRule("app", "code.exe"), FocusRule("title", r"overleaf")]


def test_app_rule_marks_its_app_as_focus():
    """The common rule: "my editor is focus work"."""
    assert classify(_EDITOR, _RULES) is ForegroundState.FOCUS


def test_window_no_rule_covers_is_unfocused():
    """Anything the rules don't name is time away from focus work."""
    assert classify(_VIDEO, _RULES) is ForegroundState.UNFOCUSED


def test_title_rule_marks_matching_browser_tab_as_focus():
    """A title rule picks one tab out of a browser the app rule can't split."""
    paper = ForegroundInfo(app="chrome.exe", title="Thesis - Online LaTeX Editor Overleaf")
    assert classify(paper, _RULES) is ForegroundState.FOCUS


def test_title_rule_is_a_regex_searched_anywhere_in_the_title():
    """Users write a fragment or a pattern, not the whole title."""
    rules = [FocusRule("title", r"^jira|confluence$")]
    assert classify(ForegroundInfo("msedge.exe", "JIRA board"), rules) is ForegroundState.FOCUS
    assert classify(ForegroundInfo("msedge.exe", "wiki Confluence"), rules) is (
        ForegroundState.FOCUS
    )
    assert classify(ForegroundInfo("msedge.exe", "a jira page"), rules) is (
        ForegroundState.UNFOCUSED
    )


def test_app_rule_does_not_match_another_app_containing_its_name():
    """`code.exe` names one program; it must not swallow `vscode.exe`-like names."""
    other = ForegroundInfo(app="xcode.exe", title="")
    assert classify(other, [FocusRule("app", "code.exe")]) is ForegroundState.UNFOCUSED


@pytest.mark.parametrize(
    ("rule", "info"),
    [
        (FocusRule("app", "Code.EXE"), ForegroundInfo("code.exe", "x")),
        (FocusRule("app", "code.exe"), ForegroundInfo("CODE.EXE", "x")),
        (FocusRule("title", "OVERLEAF"), ForegroundInfo("chrome.exe", "overleaf")),
        (FocusRule("title", "overleaf"), ForegroundInfo("chrome.exe", "OverLeaf")),
    ],
)
def test_matching_ignores_case(rule, info):
    """Windows file names ignore case, and users don't type titles exactly."""
    assert classify(info, [rule]) is ForegroundState.FOCUS


def test_app_rule_never_matches_an_unnamed_process():
    """The adapter reports app "" when Windows won't name the process."""
    unnamed = ForegroundInfo(app="", title="Some window")
    assert classify(unnamed, [FocusRule("app", "code.exe")]) is ForegroundState.UNFOCUSED
    assert classify(unnamed, [FocusRule("title", "some")]) is ForegroundState.FOCUS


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
    assert classify(info, _RULES) is ForegroundState.NEUTRAL


def test_acuity_run_from_source_is_neutral_when_caller_names_its_app():
    """Run from source, Acuity's window belongs to the Python interpreter."""
    own = ForegroundInfo("python.exe", "Acuity")
    assert classify(own, _RULES, own_app="python.exe") is ForegroundState.NEUTRAL
    assert classify(own, _RULES) is ForegroundState.UNFOCUSED


def test_file_explorer_window_is_not_neutral():
    """Only the shell's own surfaces are neutral, not a folder the user browses."""
    folder = ForegroundInfo("explorer.exe", "Downloads")
    assert classify(folder, _RULES) is ForegroundState.UNFOCUSED


def test_neutral_shell_wins_over_a_matching_rule():
    """A title rule like ".*" must not turn the lock screen into focus work."""
    assert classify(None, [FocusRule("title", ".*")]) is ForegroundState.NEUTRAL


@pytest.mark.parametrize("info", [_EDITOR, _VIDEO, None])
def test_no_rules_means_unknown(info):
    """With no rules the feature is off: no verdict, so head pose runs as usual."""
    assert classify(info, []) is ForegroundState.UNKNOWN


def test_rule_rejects_an_unknown_kind():
    """A typo in saved config must fail loudly, not silently match nothing."""
    with pytest.raises(ValueError, match="kind"):
        FocusRule("exe", "code.exe")


def test_rule_rejects_an_invalid_title_regex():
    """A broken pattern is reported when the rule is made, not on every poll."""
    with pytest.raises(ValueError, match="regex"):
        FocusRule("title", "(unclosed")
