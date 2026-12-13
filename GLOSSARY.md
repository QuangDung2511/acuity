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
The window tracker's verdict on the window in front: **focus** (the user's focus rules name it), **unfocused** (they don't), **neutral** (Acuity itself, the lock screen, the desktop, a task switcher) or **unknown** (no tracker, tracking switched off, or no rules). While it is unfocused the window tracker owns the distraction, and the head-pose timer pauses so one distraction raises one alert.
_Avoid_: window focus (OS keyboard focus is something else), app state

**Focus rule**:
One entry in the user's list of what counts as focus work: an app, named by its executable (`code.exe`), or a window title pattern. No rules at all means the window tracker is off.
_Avoid_: whitelist, allow-list

**Focus watcher**:
The part of the window tracker that checks the window in front once a second during a focus block, and only then. It turns each check into a foreground state and feeds the window-distraction episode.
_Avoid_: window poller, monitor

**Window-distraction episode**:
One stretch spent off focus work, from the first unfocused window until the user is back on focus work for the return grace. It raises at most one alert, once its unfocused time passes the threshold; neutral time neither adds to it nor ends it.
_Avoid_: window event (the alert is the event; the episode is the stretch)

**Return grace**:
How long focus work must hold, without a break, before a window-distraction episode ends. A quick look back at focus work doesn't end it.
_Avoid_: cooldown, debounce
