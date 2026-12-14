# Tests for the bundled alert sounds in assets/sounds/.
# ─────────────────────────────────────────────────────────────────
# Bluetooth earbuds that have been idle drop the start of a sound while
# their link wakes, which can be all of a short clip.  Each bundled clip
# therefore opens with silence long enough to wake the link, and the
# alert itself comes after it.  Reads the shipped files with the
# standard library only: no QtMultimedia, so it runs in the main suite.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import struct
import wave

import pytest

from acuity.system.assets import assets_dir

# The wake-up padding every clip must carry, written out here rather
# than read from the generator, so a generator change cannot pass by
# construction.
_LEADING_SILENCE_S = 0.4

_BUNDLED = (
    "distraction.wav",
    "fatigue_warning.wav",
    "fatigue.wav",
    "rest_start.wav",
    "rest_end.wav",
)


def _split(name: str) -> tuple[list[int], list[int], int]:
    """Return a bundled clip's 16-bit mono samples split at the padding:
    (lead, rest, expected lead length in samples)."""
    with wave.open(str(assets_dir() / "sounds" / name), "rb") as wav:
        assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
        n = wav.getnframes()
        samples = list(struct.unpack(f"<{n}h", wav.readframes(n)))
        lead_n = int(_LEADING_SILENCE_S * wav.getframerate())
    return samples[:lead_n], samples[lead_n:], lead_n


@pytest.mark.parametrize("name", _BUNDLED)
def test_bundled_sound_opens_with_wake_up_silence(name):
    """The first 0.4 s of every clip is silence, so a Bluetooth link that
    wakes during it loses nothing the user needed to hear."""
    lead, _, lead_n = _split(name)

    assert len(lead) == lead_n, "clip shorter than the padding"
    assert max(abs(s) for s in lead) == 0


@pytest.mark.parametrize("name", _BUNDLED)
def test_bundled_sound_has_its_alert_after_the_silence(name):
    """The padding comes before the alert and does not replace it: the
    clip goes on past the silence, and what follows is not silent."""
    _, rest, _ = _split(name)

    assert any(rest)
