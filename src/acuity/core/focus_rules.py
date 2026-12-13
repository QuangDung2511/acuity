# Focus rules: is the window in front the user's focus work?
# ─────────────────────────────────────────────────────────────────
# Responsibilities:
#   • FocusRule: one user rule, naming focus work by app (executable
#     basename) or by window title (a regex).
#   • classify(): turn the foreground window and the rules into a
#     ForegroundState for the window engine and the head-pose pause.
#   • rules_from_data() / rules_to_data(): the saved form of the rules,
#     a JSON-ready list of {"kind", "pattern"}.  The callers do the I/O.
#
# Thread: pure.  No Qt and no I/O; the window tracker calls classify()
# on the GUI thread once per poll.
#
# Design:
#   • Matching ignores case.  An app rule is an exact basename
#     (code.exe), so it never swallows a program whose name merely
#     contains it; a title rule is searched anywhere in the title,
#     because users write a fragment, not the whole title.
#   • Rules are checked when made: an unknown kind or a broken regex
#     raises ValueError, so a bad saved rule fails loudly once instead
#     of silently matching nothing on every poll.
#   • Order: no rules → UNKNOWN (the feature is off), then the neutral
#     windows, then the rules.  Neutral comes before the rules so a
#     broad title rule cannot turn the lock screen into focus work.
#   • NEUTRAL is time spent passing through: no foreground window or
#     the lock screen, the shell (desktop, taskbar, Start, Search),
#     task switchers, and Acuity's own window.  The shell is matched by
#     the Windows names the foreground adapter reports; a file-manager
#     window (explorer.exe with a folder title) is not shell.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, get_args

from acuity.core.foreground_state import ForegroundState
from acuity.system.foreground import ForegroundInfo

RuleKind = Literal["app", "title"]
_KINDS: tuple[str, ...] = get_args(RuleKind)

# The executable of the packaged app.  Run from source, Acuity's window
# belongs to the Python interpreter, so the caller passes that instead.
OWN_APP_DEFAULT = "acuity.exe"

# Lock and sign-in screens: the user is not at the desk's work at all.
_LOCK_APPS = frozenset({"lockapp.exe", "logonui.exe"})
# Shell surfaces that run in their own process: Start and Search
# (searchapp.exe is Windows 10's name for Search).
_SHELL_APPS = frozenset({"startmenuexperiencehost.exe", "searchhost.exe", "searchapp.exe"})
# explorer.exe windows that are the shell rather than a folder: the
# taskbar and desktop layers (empty title), the desktop itself, and the
# Alt+Tab and Win+Tab switchers.  Titles are lowercased.
_EXPLORER_SHELL_TITLES = frozenset({"", "program manager", "task switching", "task view"})


@dataclass(frozen=True)
class FocusRule:
    """One user rule naming focus work.

    Parameters
    ----------
    kind : "app" or "title"
        ``app`` matches the executable basename exactly; ``title`` is a
        regex searched anywhere in the window title.  Both ignore case.
    pattern : str
        The basename (``code.exe``) or the title regex.

    Raises
    ------
    ValueError
        For an unknown kind or a title pattern that is not a valid regex.
    """

    kind: RuleKind
    pattern: str
    _regex: re.Pattern[str] | None = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"Focus rule kind must be one of {_KINDS}, got {self.kind!r}.")
        if self.kind == "title":
            try:
                regex = re.compile(self.pattern, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"Focus rule title regex is invalid: {exc}") from exc
            object.__setattr__(self, "_regex", regex)

    def matches(self, info: ForegroundInfo) -> bool:
        """Whether this rule names *info* as focus work."""
        if self._regex is not None:
            return self._regex.search(info.title) is not None
        return bool(info.app) and info.app.lower() == self.pattern.lower()


def rules_from_data(data: object) -> list[FocusRule]:
    """Rules from their saved form, a list of ``{"kind", "pattern"}``.

    Raises
    ------
    ValueError
        If *data* is not that shape or any rule in it is invalid.  The
        message never quotes a pattern, which may be part of a title.
    """
    if not isinstance(data, list):
        raise ValueError(f"saved focus rules must be a list, got {type(data).__name__}")
    rules = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("pattern"), str):
            raise ValueError("each saved focus rule needs a kind and a string pattern")
        rules.append(FocusRule(item.get("kind"), item["pattern"]))
    return rules


def rules_to_data(rules: Iterable[FocusRule]) -> list[dict[str, str]]:
    """The saved form of *rules*, read back by :func:`rules_from_data`."""
    return [{"kind": rule.kind, "pattern": rule.pattern} for rule in rules]


def classify(
    info: ForegroundInfo | None,
    rules: Iterable[FocusRule],
    *,
    own_app: str = OWN_APP_DEFAULT,
) -> ForegroundState:
    """Decide what the foreground window says about the user's focus.

    Parameters
    ----------
    info : ForegroundInfo or None
        The foreground window from the adapter; None when there is none.
    rules : iterable of FocusRule
        The user's focus rules.  None at all means ``UNKNOWN``.
    own_app : str
        Executable basename of Acuity's own process, whose windows are
        neutral.

    Returns
    -------
    ForegroundState
        ``UNKNOWN`` with no rules, ``NEUTRAL`` for the windows listed in
        the module header, else ``FOCUS`` if any rule matches and
        ``UNFOCUSED`` if none does.
    """
    rules = list(rules)
    if not rules:
        return ForegroundState.UNKNOWN
    if info is None or _is_neutral(info, own_app):
        return ForegroundState.NEUTRAL
    if any(rule.matches(info) for rule in rules):
        return ForegroundState.FOCUS
    return ForegroundState.UNFOCUSED


def _is_neutral(info: ForegroundInfo, own_app: str) -> bool:
    app = info.app.lower()
    # An unnamed process (app "") is never taken for Acuity itself.
    if (app and app == own_app.lower()) or app in _LOCK_APPS or app in _SHELL_APPS:
        return True
    return app == "explorer.exe" and info.title.lower() in _EXPLORER_SHELL_TITLES
