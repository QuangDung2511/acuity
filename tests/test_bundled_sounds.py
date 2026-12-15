# Tests for the bundled alert sounds in assets/sounds/.
# ─────────────────────────────────────────────────────────────────
# Bluetooth earbuds that have been idle drop the start of a sound while
# their link wakes, which can be all of a short clip.  Each bundled clip
# therefore opens with a wake-up lead-in, and the alert comes after it.
# By-hand listening test (one pair of earbuds, 70 s idle, one trial per
# variant): 0.4 s of digital silence did not wake the link in time;
# 0.4 s of very quiet noise (about -50 dBFS) did.  So the lead-in must
# carry signal throughout, yet stay far below the alert.  Reads the
# shipped files with the standard library only: no QtMultimedia, so it
# runs in the main suite.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import struct
import wave

import pytest

from acuity.system.assets import assets_dir

# The lead-in every clip must carry, written out here rather than read
# from the generator, so a generator change cannot pass by construction.
_LEAD_IN_S = 0.4
# Quiet ceiling for the lead-in: -40 dBFS, 10 dB above the -50 dBFS that
# worked, so the hiss stays far below the alert.
_LEAD_IN_CEILING = round(32767 * 10 ** (-40 / 20))  # 328
# Digital silence anywhere this long counts as a gap in the lead-in.
_GAP_S = 0.05

_BUNDLED = (
    "distraction.wav",
    "fatigue_warning.wav",
    "fatigue.wav",
    "rest_start.wav",
    "rest_end.wav",
)


def _split(name: str) -> tuple[list[int], list[int], int, int]:
    """Return a bundled clip's 16-bit mono samples split at the lead-in:
    (lead, rest, expected lead length in samples, sample rate)."""
    with wave.open(str(assets_dir() / "sounds" / name), "rb") as wav:
        assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
        n = wav.getnframes()
        samples = list(struct.unpack(f"<{n}h", wav.readframes(n)))
        rate = wav.getframerate()
    lead_n = int(_LEAD_IN_S * rate)
    return samples[:lead_n], samples[lead_n:], lead_n, rate


@pytest.mark.parametrize("name", _BUNDLED)
def test_bundled_sound_lead_in_carries_signal_throughout(name):
    """No stretch of the first 0.4 s is digital silence: a lead-in of
    zeros did not wake idle earbuds, so the alert after it was lost."""
    lead, _, lead_n, rate = _split(name)
    gap_n = int(_GAP_S * rate)

    assert len(lead) == lead_n, "clip shorter than the lead-in"
    silent_chunks = [i for i in range(0, lead_n, gap_n) if not any(lead[i : i + gap_n])]
    assert not silent_chunks, f"silent stretches start at samples {silent_chunks}"


@pytest.mark.parametrize("name", _BUNDLED)
def test_bundled_sound_lead_in_is_quiet(name):
    """The lead-in stays at or below -40 dBFS, so what the user hears is
    the alert, not the wake-up signal in front of it."""
    lead, _, _, _ = _split(name)

    assert max(abs(s) for s in lead) <= _LEAD_IN_CEILING


@pytest.mark.parametrize("name", _BUNDLED)
def test_bundled_sound_has_its_alert_after_the_lead_in(name):
    """The lead-in comes before the alert and does not replace it: the
    clip goes on past it, louder than the lead-in's ceiling."""
    _, rest, _, _ = _split(name)

    assert max((abs(s) for s in rest), default=0) > _LEAD_IN_CEILING
