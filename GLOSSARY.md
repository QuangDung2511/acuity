# Acuity

A desktop app that watches the user through the webcam during focus sessions and detects fatigue and distraction, entirely on the user's machine.

## Camera

**Frame source**:
Where the pipeline's images come from: a webcam, or a video file standing in for one in tests and replays.
_Avoid_: capture, feed, stream

**Camera adapter**:
The platform-specific part that decides how the webcam is opened on each operating system, and whether it can be opened there at all.
_Avoid_: camera driver, backend (when meaning the whole adapter)

## Power

**Sleep inhibit**:
The request that stops the computer sleeping or turning off its screen. Acuity holds it during a focus block, including a pause short enough to keep the camera, and releases it on rest, away, a pause long enough to release the camera, session end and quit.
_Avoid_: keep-awake, wake lock

**Power adapter**:
The platform-specific part that places and releases the sleep inhibit, and says whether it can on this operating system.
_Avoid_: power manager
