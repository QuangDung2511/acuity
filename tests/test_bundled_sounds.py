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

# The agreed wake-up padding (the alert-sound ticket's spec), not read
# from the generator, so a generator change cannot pass by construction.
_LEADING_SILENCE_S = 0.4

_BUNDLED = (
    "distraction.wav",
    "fatigue_warning.wav",
    "fatigue.wav",
    "rest_start.wav",
    "rest_end.wav",
)


def _samples(name: str) -> tuple[list[int], int]:
    """Return the 16-bit mono samples of a bundled clip and its rate."""
    with wave.open(str(assets_dir() / "sounds" / name), "rb") as wav:
        assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
        n = wav.getnframes()
        return list(struct.unpack(f"<{n}h", wav.readframes(n))), wav.getframerate()


@pytest.mark.parametrize("name", _BUNDLED)
def test_bundled_sound_opens_with_wake_up_silence(name):
    """The first 0.4 s of every clip is silence, so a Bluetooth link that
    wakes during it loses nothing the user needed to hear."""
    samples, rate = _samples(name)
    lead = samples[: int(_LEADING_SILENCE_S * rate)]

    assert len(lead) == int(_LEADING_SILENCE_S * rate), "clip shorter than the padding"
    assert max(abs(s) for s in lead) == 0


@pytest.mark.parametrize("name", _BUNDLED)
def test_bundled_sound_has_its_alert_after_the_silence(name):
    """The padding comes before the alert and does not replace it: the
    rest of the clip is clearly audible (a quarter of full scale or more)."""
    samples, rate = _samples(name)
    rest = samples[int(_LEADING_SILENCE_S * rate) :]

    assert max((abs(s) for s in rest), default=0) >= 32767 // 4
