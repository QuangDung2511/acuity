# By-hand listening test: which wake-up lead-in gets an alert through idle Bluetooth earbuds.
# ─────────────────────────────────────────────────────────────────
# Run it before changing how alert sounds start, and to check a new
# output device.  Only a person can tell whether a sound reached the
# ear: a loopback capture sees the mixer, not what an idle Bluetooth
# link drops while it wakes.
#
# Each trial lets the output sit idle (no audio at all) for IDLE_S,
# then plays the distraction clip through QMediaPlayer + QAudioOutput,
# the same path the app uses, and asks whether you heard it.  Trial
# order is shuffled and the names are shown only at the end, so you
# listen blind.  Variants:
#
#   pad_0.4_zeros   0.4 s of digital silence, then the clip
#   pad_1.0_zeros   1.0 s of digital silence
#   pad_2.0_zeros   2.0 s of digital silence
#   pad_0.4_noise   0.4 s of noise at -50 dBFS
#   keepalive       no lead-in; a second player streams silence to the
#                   same device through the idle wait
#
# The first run (one pair of earbuds, one trial each) missed only
# pad_0.4_zeros, which is why the bundled clips open with the noise.
#
# Run from the repo root, earbuds in and set as the default output,
# every other app silent; about 7 minutes:
#
#     .venv\Scripts\python.exe tools\listening_test.py
#
# Clips go to a temporary folder; results are printed, not saved.
#
# Thread: standalone CLI (Qt event loop on the main thread only).
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import random
import struct
import sys
import tempfile
import time
import wave
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer, QUrl
from PySide6.QtMultimedia import QAudioDevice, QAudioOutput, QMediaDevices, QMediaPlayer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_default_sounds as gen  # noqa: E402

IDLE_S = 70.0  # well past the idle time that lost alerts by hand (about 1 min)
_NOISE_PEAK = 10 ** (-50 / 20)
_CLIP_PEAK = 0.85


def _zeros(duration_s: float) -> list[float]:
    return [0.0] * int(gen.SAMPLE_RATE * duration_s)


def _noise(duration_s: float) -> list[float]:
    rng = random.Random(0)
    return [rng.uniform(-_NOISE_PEAK, _NOISE_PEAK) for _ in _zeros(duration_s)]


def _write(path: Path, samples: list[float]) -> Path:
    """Write samples as they are (no normalising) to a 16-bit mono WAV."""
    frames = b"".join(struct.pack("<h", int(s * 32767)) for s in samples)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(gen.SAMPLE_RATE)
        wav.writeframes(frames)
    return path


def _build_clips(folder: Path) -> tuple[dict[str, Path], Path]:
    clip = gen.distraction()
    loudest = max(abs(s) for s in clip)
    clip = [s * _CLIP_PEAK / loudest for s in clip]
    variants = {
        "pad_0.4_zeros": _zeros(0.4) + clip,
        "pad_1.0_zeros": _zeros(1.0) + clip,
        "pad_2.0_zeros": _zeros(2.0) + clip,
        "pad_0.4_noise": _noise(0.4) + clip,
        "keepalive": clip,
    }
    clips = {name: _write(folder / f"{name}.wav", s) for name, s in variants.items()}
    return clips, _write(folder / "silence_long.wav", _zeros(IDLE_S + 10.0))


def _wait(seconds: float) -> None:
    loop = QEventLoop()
    QTimer.singleShot(int(seconds * 1000), loop.quit)
    loop.exec()


def _player(device: QAudioDevice) -> tuple[QMediaPlayer, QAudioOutput]:
    player = QMediaPlayer()
    output = QAudioOutput(device)
    output.setVolume(1.0)
    player.setAudioOutput(output)
    return player, output


def main() -> None:
    app = QCoreApplication(sys.argv)  # noqa: F841  (QtMultimedia needs one)
    device = QMediaDevices.defaultAudioOutput()
    print(f"Default output: {device.description()}")
    if input("Is that the device under test, with nothing else playing? [y/n] ") != "y":
        print("Set it as the default output, silence other apps, and run again.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        clips, silence = _build_clips(Path(tmp))
        order = list(clips)
        random.shuffle(order)
        alert_player, _alert_out = _player(device)
        keep_player, _keep_out = _player(device)

        answers: dict[str, str] = {}
        for i, name in enumerate(order, 1):
            print(f"\nTrial {i} of {len(order)}: stay quiet, nothing else playing.")
            if name == "keepalive":
                keep_player.setSource(QUrl.fromLocalFile(str(silence)))
                keep_player.play()
            start = time.monotonic()
            while (left := IDLE_S - (time.monotonic() - start)) > 0:
                print(f"  idle... {left:4.0f} s", end="\r", flush=True)
                _wait(min(5.0, left))
            print("  >>> playing now, listen for two quick blips          ")
            alert_player.setSource(QUrl.fromLocalFile(str(clips[name])))
            alert_player.play()
            _wait(3.0)
            alert_player.stop()
            keep_player.stop()
            answer = ""
            while answer not in ("y", "p", "n"):
                answer = input("  Heard it?  y = both blips,  p = part,  n = nothing: ").strip()
            answers[name] = answer
        alert_player.setSource(QUrl())  # release the files before the folder goes
        keep_player.setSource(QUrl())

    print(f"\nResults (idle {IDLE_S:.0f} s, {device.description()}):")
    for name in clips:
        print(f"  {name:<15} {answers[name]}")


if __name__ == "__main__":
    main()
