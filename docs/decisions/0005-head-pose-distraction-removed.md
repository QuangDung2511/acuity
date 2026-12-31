# 0005 — Head-pose distraction removed

**Status:** accepted (v0.2).

Acuity no longer raises a distraction alert from head pose. The window tracker is the main distraction method, and an opt-in activity signal (keyboard and mouse idle time on a focus window) refines it.

## Context

The head-pose engine timed how long the face pointed away from its calibrated baseline, and counted a lost face with the body still in frame as looking away. At a desk the two postures it misreads are the two most common ones: reading and writing look down, and writing on paper needed its own switch (Desk Writing Mode) that turned the head-pose timer off altogether. Hand testing of the first release found it unreliable. Its v0.1 alerts were never labelled (private corpus, n=1), so there is no measured false-positive rate; the decision rests on the structural failure and on the maintainer's hand tests. The window tracker, by contrast, can say exactly which app it fired on.

## Decision

- Removed: the head-pose distraction engine, its threshold setting, Desk Writing Mode, the pose timer in the debug overlay, and the head-pose pause that kept one distraction from raising two alerts.
- Kept: the face landmarker's pitch and yaw and the calibrated head baseline, because the fatigue guards read them (ADR 0002), and body detection, because presence uses it to tell "face out of frame" from "left the desk".
- Past head-pose events stay in the database and in Insights as history.

## Consequences

- Distraction away from the screen while a focus window stays in front (a phone, paper) is caught only by the activity signal, and only for users who work at the keyboard. Study on paper has no distraction detection; that is accepted.
- On macOS and Linux, where the foreground adapter is not built yet, Acuity has no distraction detection until it is.
