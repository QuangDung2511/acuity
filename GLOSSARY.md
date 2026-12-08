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

## Distraction

**Head pose**:
Where the face points, as pitch (up/down) and yaw (left/right) read from the face landmarker's transformation matrix and compared with the block's calibrated baseline. A sideways lean or head tilt is not head pose.
_Avoid_: gaze (Acuity does not track the eyes' direction), torso-relative pitch

**Foreground state**:
The window tracker's verdict on the window in front: **focus** (the user's focus rules name it), **unfocused** (they don't), **neutral** (Acuity itself, the lock screen, the desktop, a task switcher) or **unknown** (no tracker or no rules). While it is unfocused the window tracker owns the distraction, and the head-pose timer pauses so one distraction raises one alert.
_Avoid_: window focus (OS keyboard focus is something else), app state
