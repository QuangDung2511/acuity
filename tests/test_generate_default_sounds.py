# Tests for tools/generate_default_sounds.py against the shipped sounds.
# ─────────────────────────────────────────────────────────────────
# The WAVs in assets/sounds/ are generated, then committed.  Nothing
# else ties the two together, so a retuned sound that was never
# regenerated, or a WAV edited by hand, would ship unnoticed.
# Seam: the script's main(), pointed at a throwaway folder, compared
# byte for byte with the shipped files.  The generator is deterministic
# (any noise it uses is seeded), so equal bytes is the right bar.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import importlib.util
from pathlib import Path

from acuity.system.assets import assets_dir

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "generate_default_sounds.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_default_sounds", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shipped_sounds_are_what_the_generator_writes(tmp_path, monkeypatch):
    """Regenerating gives the same five files, byte for byte, as the ones
    the app ships, so the generator stays the source of truth for them."""
    generator = _load_generator()
    monkeypatch.setattr(generator, "_OUT_DIR", tmp_path)

    generator.main()

    shipped = assets_dir() / "sounds"
    written = sorted(p.name for p in tmp_path.glob("*.wav"))
    assert written == sorted(p.name for p in shipped.glob("*.wav"))
    differ = [n for n in written if (tmp_path / n).read_bytes() != (shipped / n).read_bytes()]
    assert not differ, f"shipped sounds that differ from the generator: {differ}"
