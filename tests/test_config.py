# Tests for ConfigManager's JSON values.
# ─────────────────────────────────────────────────────────────────
# Structured settings (the focus rules) are stored as a JSON string in
# the INI file.  They must survive a restart, and a value that no
# longer parses must fall back to the default with a warning instead of
# crashing the app or vanishing silently.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import logging

from acuity.utils.config import ConfigManager


def test_json_value_survives_a_restart():
    """Rules saved in one run are the rules the next run reads, commas,
    quotes and backslashes included (an INI file treats those specially)."""
    rules = [
        {"kind": "app", "pattern": "code.exe"},
        {"kind": "title", "pattern": r"Overleaf, \"draft\" \d+"},
    ]
    cfg = ConfigManager()
    cfg.set_json("focus_rules", rules)
    cfg.sync()

    assert ConfigManager().get_json("focus_rules") == rules


def test_unparseable_json_falls_back_to_default_loudly(caplog):
    """A corrupt settings file means no rules (the feature is off), and
    the log says why, so the user is not left wondering."""
    cfg = ConfigManager()
    cfg.set("focus_rules", "[{not json")
    cfg.sync()

    with caplog.at_level(logging.WARNING):
        value = ConfigManager().get_json("focus_rules")

    assert value == []
    assert any("focus_rules" in r.getMessage() for r in caplog.records)
