# Acuity

A desktop app that watches the user through the webcam during focus sessions and detects fatigue and distraction, entirely on the user's machine.

## Camera

**Frame source**:
Where the pipeline's images come from: a webcam, or a video file standing in for one in tests and replays.
_Avoid_: capture, feed, stream

**Camera adapter**:
The platform-specific part that decides how the webcam is opened on each operating system, and whether it can be opened there at all.
_Avoid_: camera driver, backend (when meaning the whole adapter)

**Head pose**:
Where the face points, as pitch (up/down) and yaw (left/right) read from the face landmarker's transformation matrix and compared with the block's calibrated baseline. A sideways lean or head tilt is not head pose. The fatigue guards read it; it raises no alert of its own.
_Avoid_: gaze (Acuity does not track the eyes' direction), torso-relative pitch

## Power

**Sleep inhibit**:
The request that stops the computer sleeping or turning off its screen. Acuity holds it during a focus block, including a pause short enough to keep the camera, and releases it on rest, away, a pause long enough to release the camera, session end and quit.
_Avoid_: keep-awake, wake lock

**Power adapter**:
The platform-specific part that places and releases the sleep inhibit, and says whether it can on this operating system.
_Avoid_: power manager

## Presence

**Presence**:
Whether the user is at the desk, judged from the camera: the face is seen, a person is seen without the face, or neither. Losing the face is not leaving; only "neither", held for the absence confirmation, sends a focus block away.
_Avoid_: face detection (when meaning presence), attendance

**Absence confirmation**:
How long neither the face nor a person must stay unseen before a focus block goes away, so one dropped frame never ends a block. Keyboard or mouse input during it, with activity tracking on, also counts as being there.
_Avoid_: away threshold (the longer wait before an absence is recorded as an Away event)

## Distraction

**Foreground state**:
The window tracker's verdict on the window in front: **focus** (a focus rule names it), **unfocused** (a distraction rule names it, or no rule names it), **neutral** (Acuity itself, the lock screen, the desktop, a task switcher) or **unknown** (no tracker, tracking switched off, or no focus rules).
_Avoid_: window focus (OS keyboard focus is something else), app state

**Focus rule**:
One entry in the user's list of what counts as focus work: an app, named by its executable (`code.exe`), or a site rule. With no focus rules the window tracker is off, whatever distraction rules exist. When rules disagree about a window, a site rule beats an app rule, and between two site rules focus wins.
_Avoid_: whitelist, allow-list

**Distraction rule**:
One entry in the user's list of what counts as a distraction: an app or a site rule, written like a focus rule. It lets Acuity tell a known distraction from a window it has never been told about.
_Avoid_: blacklist, block-list

**Site rule**:
A focus or distraction rule that names a website by a piece of a browser window's title, usually the site's own name ("Overleaf"). It matches browser windows only, and it beats an app rule for the same window, so a browser can be focus while one site in it is a distraction.
_Avoid_: title rule, URL rule (Acuity never sees the address), tab rule

**Unclassified window**:
A window that no focus rule and no distraction rule names. It counts as unfocused, the same as a known distraction; what sets it apart is that Acuity may ask the user to classify it.
_Avoid_: new app, unknown window (unknown is a foreground state)

**Focus watcher**:
The part of the window tracker that checks the window in front once a second during a focus block, and only then. It turns each check into a foreground state and feeds the window-distraction episode.
_Avoid_: window poller, monitor

**Window-distraction episode**:
One stretch spent off focus work, from the first unfocused moment until the user is back on focus work for the return grace. An unfocused moment is an unfocused window, or, with activity tracking on, a focus window left idle past the idle grace. Its alert fires once its unfocused time passes the threshold, and a reminder repeats at a fixed interval while it lasts. Switching from one unfocused app to another does not start a new episode; neutral time neither adds to it nor ends it.
_Avoid_: window event (the alert is the event; the episode is the stretch)

**Return grace**:
How long focus work must hold, without a break, before a window-distraction episode ends. A quick look back at focus work doesn't end it.
_Avoid_: cooldown, debounce

**Idle grace**:
How long a focus window may go without any keyboard or mouse input before the time counts as unfocused, when activity tracking is on. Reading a page or thinking stays inside it. Acuity knows only that input stopped, never what was typed.
_Avoid_: idle timeout, AFK, keystroke tracking

**Countdown bar**:
The small strip at the top centre of the screen that shows, while a window-distraction episode lasts, what it is about (the app, the site, or idle) and the time left to the alert or the next reminder. Clicks pass through it, except while an alert about an unclassified window offers to mark it as focus or distraction.
_Avoid_: timer, progress bar, HUD

**Glow**:
The outline drawn around the window in front when that window is unfocused, a known distraction or an unclassified window, so the user sees what counts against them. A focus window never has one.
_Avoid_: highlight, border, overlay (the glow and the countdown bar are two things)

## Fatigue

**Sleepiness rating**:
The user's own answer, at a rest (or at session end, for the last block), to how sleepy they were in the focus block just ended, on the 9-point Karolinska Sleepiness Scale. It is the reference the fatigue model is judged against, not an input to it.
_Avoid_: fatigue label (labels rate alerts), KSS score (the scale, not the answer)

## Alerts

**Test alert**:
An alert the user fires on request, through the same sound, notification and dialog as the real one, with no detector behind it. It shows what an alert looks and sounds like without having to be tired or distracted.
_Avoid_: demo mode, fake alert
