# Focus rules: is the window in front the user's focus work?
# ─────────────────────────────────────────────────────────────────
# Responsibilities:
#   • Rule: one user rule, naming a window by app (executable basename)
#     or by site (a regex in a browser window's title).  The same rule
#     type serves both lists, focus rules and distraction rules.
#   • classify(): turn the foreground window and both lists into a
#     Verdict: the ForegroundState for the window engine, whether the
#     window is unclassified, and a browser window's site name.
#   • site_name(): the site's own part of a browser title, the one
#     name for "the site" wherever Acuity shows it.
#   • site_rule(): a site rule from plain text, matched literally.
#   • rules_from_data() / rules_to_data(): the saved form of one list,
#     a JSON-ready list of {"kind", "pattern"}.  The callers do the I/O.
#
# Thread: pure.  No Qt and no I/O; the window tracker calls classify()
# on the GUI thread once per poll.
#
# Design:
#   • Matching ignores case.  An app rule is an exact basename
#     (code.exe), so it never swallows a program whose name merely
#     contains it.  A site rule is searched anywhere in the title,
#     because a site names itself in part of it, and matches only
#     browsers on a built-in list: with site rules beating app rules,
#     "YouTube" searched in every title would beat the editor's focus
#     rule on youtube_client.py.
#   • Rules are checked when made: an unknown kind or a broken regex
#     raises ValueError, so a bad saved rule fails loudly once instead
#     of silently matching nothing on every poll.  Errors never quote a
#     pattern, which may be part of a title.
#   • Order: no focus rules → UNKNOWN (the feature is off, whatever
#     distraction rules exist), then the neutral windows, then every
#     matching rule, site before app and then focus before distraction,
#     the first one deciding: "YouTube" as a distraction
#     beats Chrome as focus, and "Lecture" as focus beats "YouTube" as a
#     distraction.  No matching rule → UNFOCUSED, flagged unclassified,
#     as v0.1 counted any window the rules did not name.  Neutral comes
#     before the rules so a broad rule cannot turn the lock screen into
#     focus or distraction time.
#   • v0.1 saved "title" rules; they load as site rules.  Their
#     hand-written regexes keep working, while text picked or typed now
#     is saved escaped by site_rule() and matches literally.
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

RuleKind = Literal["app", "site"]
_KINDS: tuple[str, ...] = get_args(RuleKind)

# Browsers, whose window title is the front tab's title: the only
# windows site rules match.  A browser missing here is a plain app.
_BROWSERS = frozenset(
    {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe", "arc.exe"}
)

# A browser title is the page's title plus the browser's name, after
# " - " (Firefox: an em dash, and "Private Browsing" after its name in a
# private window).  Only Edge puts a profile name before its own name,
# so only its name may take one.  Arc's tail is assumed to be
# like Chrome's: no Arc window was to hand to check it, and a title
# without that tail splits the same way.
_TAIL = re.compile(
    r"\s+[-–—]\s+"
    r"(?:(?:[^-–—]+\s+[-–—]\s+)?Microsoft\u200b? Edge"
    r"|Google Chrome|Mozilla Firefox(?: Private Browsing)?|Brave|Opera|Vivaldi|Arc)$"
)
# Edge's "and 4 more pages" (the window's other tabs), and an unread
# count such as "(3) " or "(20+) " in front of the page's title.
_MORE_PAGES = re.compile(r"\s+and \d+ more pages?$")
_COUNT = re.compile(r"^\(\d+\+?\)\s*")
_PART_SEPARATOR = re.compile(r"\s+[-–—|·•]\s+")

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
class Rule:
    """One user rule: a focus rule or a distraction rule.

    Which list a rule belongs to is where it is kept, not part of it.

    Parameters
    ----------
    kind : "app" or "site"
        ``app`` matches the executable basename exactly; ``site`` is a
        regex searched anywhere in the title of a browser window, and
        never matches another app's window.  Both ignore case.
    pattern : str
        The basename (``code.exe``) or the title regex.

    Raises
    ------
    ValueError
        For an unknown kind or a site pattern that is not a valid regex.
    """

    kind: RuleKind
    pattern: str
    _regex: re.Pattern[str] | None = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"Rule kind must be one of {_KINDS}, got {self.kind!r}.")
        if self.kind == "site":
            try:
                regex = re.compile(self.pattern, re.IGNORECASE)
            except re.error as exc:
                # Only the position: re.error's text can quote the pattern.
                raise ValueError(f"Site rule regex is invalid at position {exc.pos}.") from exc
            object.__setattr__(self, "_regex", regex)

    def matches(self, info: ForegroundInfo) -> bool:
        """Whether this rule names *info*."""
        if self._regex is not None:
            return is_browser(info.app) and self._regex.search(info.title) is not None
        return bool(info.app) and info.app.lower() == self.pattern.lower()


def site_name(title: str) -> str:
    """The site's name in a browser window's *title*: its last part.

    The title is split into parts with the browser's name, a profile
    name, Edge's tab count and any unread count removed.  Sites put
    their own name last ("Lecture 3 - YouTube").
    """
    page = _COUNT.sub("", _MORE_PAGES.sub("", _TAIL.sub("", title)))
    parts = [part.strip() for part in _PART_SEPARATOR.split(page)]
    return next((part for part in reversed(parts) if part), title)


def is_browser(app: str) -> bool:
    """Whether *app* (an executable basename) is a browser site rules match."""
    return app.lower() in _BROWSERS


def site_rule(text: str) -> Rule:
    """A site rule that matches *text* literally, ignoring case.

    What the user picks or types is plain text, so it is saved escaped:
    the dot in ``cppreference.com`` then matches only a dot.
    """
    # Spaces need no escape (rules are not compiled verbose), and an
    # escaped space would only confuse the user reading the list.
    return Rule("site", re.escape(text).replace("\\ ", " "))


def rules_from_data(data: object) -> list[Rule]:
    """Rules from their saved form, a list of ``{"kind", "pattern"}``.

    A saved ``"title"`` rule, the v0.1 kind, is read as a site rule.

    Raises
    ------
    ValueError
        If *data* is not that shape or any rule in it is invalid.  The
        message never quotes a pattern, which may be part of a title.
    """
    if not isinstance(data, list):
        raise ValueError(f"saved rules must be a list, got {type(data).__name__}")
    rules = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("pattern"), str):
            raise ValueError("each saved rule needs a kind and a string pattern")
        kind = item.get("kind")
        rules.append(Rule("site" if kind == "title" else kind, item["pattern"]))
    return rules


def rules_to_data(rules: Iterable[Rule]) -> list[dict[str, str]]:
    """The saved form of *rules*, read back by :func:`rules_from_data`."""
    return [{"kind": rule.kind, "pattern": rule.pattern} for rule in rules]


@dataclass(frozen=True)
class Verdict:
    """What :func:`classify` says about the window in front.

    Attributes
    ----------
    state : ForegroundState
        The foreground state.
    unclassified : bool
        True when no rule names the window (it is then ``UNFOCUSED``).
    site : str or None
        For a browser window that is ``FOCUS`` or ``UNFOCUSED``, the
        site's name (:func:`site_name`); else None.  Part of a title,
        so it stays on screen and out of events and the log.
    """

    state: ForegroundState
    unclassified: bool = False
    site: str | None = None


def classify(
    info: ForegroundInfo | None,
    focus: Iterable[Rule],
    distraction: Iterable[Rule] = (),
    *,
    own_app: str = OWN_APP_DEFAULT,
) -> Verdict:
    """Decide what the foreground window says about the user's focus.

    Parameters
    ----------
    info : ForegroundInfo or None
        The foreground window from the adapter; None when there is none.
    focus : iterable of Rule
        The user's focus rules.  None at all means ``UNKNOWN``.
    distraction : iterable of Rule
        The user's distraction rules.
    own_app : str
        Executable basename of Acuity's own process, whose windows are
        neutral.

    Returns
    -------
    Verdict
        ``UNKNOWN`` with no focus rules, ``NEUTRAL`` for the windows
        listed in the module header, else the first matching rule's
        list decides, in the order the module header gives: ``FOCUS``
        for a focus rule, ``UNFOCUSED`` for a distraction rule.  With no
        matching rule, ``UNFOCUSED`` flagged unclassified.
    """
    focus = list(focus)
    if not focus:
        return Verdict(ForegroundState.UNKNOWN)
    if info is None or _is_neutral(info, own_app):
        return Verdict(ForegroundState.NEUTRAL)
    site = (site_name(info.title) or None) if is_browser(info.app) else None
    # Every matching rule, ranked site before app, then focus before
    # distraction (False sorts first); the first one decides.
    ranks = [
        (rule.kind != "site", in_distraction)
        for in_distraction, rules in ((False, focus), (True, distraction))
        for rule in rules
        if rule.matches(info)
    ]
    if not ranks:
        return Verdict(ForegroundState.UNFOCUSED, unclassified=True, site=site)
    _, in_distraction = min(ranks)
    state = ForegroundState.UNFOCUSED if in_distraction else ForegroundState.FOCUS
    return Verdict(state, site=site)


def _is_neutral(info: ForegroundInfo, own_app: str) -> bool:
    app = info.app.lower()
    # An unnamed process (app "") is never taken for Acuity itself.
    if (app and app == own_app.lower()) or app in _LOCK_APPS or app in _SHELL_APPS:
        return True
    return app == "explorer.exe" and info.title.lower() in _EXPLORER_SHELL_TITLES
