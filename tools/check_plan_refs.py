# Plan-reference check: the mechanical half of CODING_STANDARDS.md rule 2.
# ─────────────────────────────────────────────────────────────────
# Fails on references to documents this public repo does not have:
#   • port-plan ticket numbers ("Ticket <N>", any case) in src/acuity,
#     tools and tests; the tickets live in the gitignored .scratch/;
#   • the predecessor's requirement tags (FR-<N>, NFR-<N>, §<N>) in the
#     same trees;
#   • port-plan phases ("Phase <N>", optionally a letter) in src/acuity
#     and tools, unless a colon makes them a step label ("Phase 1: ...").
# Whether evidence is summarised and ADR pointers are right stays a
# review call.
#
# Usage (from the repo root):
#   python tools/check_plan_refs.py     # exit 0 clean, 1 if any are found
#
# Thread: standalone CLI (no threads, no Qt). Stdlib only, like the
# private-data guard, so it runs before (or without) installing the package.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOTS = ("src/acuity/", "tools/", "tests/")
# (pattern, what it is, the roots it applies to)
_PATTERNS = (
    (re.compile(r"\btickets?\s+#?\d+", re.IGNORECASE), "a port-plan ticket", _ROOTS),
    (re.compile(r"\bN?FR-\d+|§ ?\d+"), "a requirement tag from the predecessor's spec", _ROOTS),
    # A trailing colon makes it a step label ("Phase 1: Calibration"), and
    # tests' scripted video scenarios name their own phases, so tests are out.
    (
        re.compile(r"\bphase\s+\d+[a-z]?\b(?!:)", re.IGNORECASE),
        "a port-plan phase (a step label takes a colon: 'Phase 1: ...')",
        ("src/acuity/", "tools/"),
    ),
)


def problem(rel: str, line: str) -> str | None:
    """Return the plan reference in *line* of the file at *rel*, or None."""
    for pattern, what, roots in _PATTERNS:
        if not rel.startswith(roots):
            continue
        match = pattern.search(line)
        if match:
            return f"'{match.group()}' is {what}; write what it means instead"
    return None


def main() -> int:
    root = Path.cwd()
    found = []
    for top in _ROOTS:
        for path in sorted((root / top).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                msg = problem(rel, line)
                if msg:
                    found.append(f"  {rel}:{n}: {msg}")
    if not found:
        return 0
    # The match is echoed and may be "§", which a Windows pipe's ANSI
    # code page would garble.
    sys.stderr.reconfigure(encoding="utf-8")
    print("References to the local plan that break CODING_STANDARDS.md rule 2:", file=sys.stderr)
    print("\n".join(found), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
