# 0006 — Where the fatigue model departs from the standards

**Status:** accepted (v0.2). This is a running record: each v0.2 fatigue change updates it, and the last update comes when v0.2's fatigue model is checked before release.

**Constants:** `PERCLOS_GATE`, `PERCLOS_WINDOW_S`, `PERCLOS_SIGNAL_SATURATION`, `FATIGUE_WARNING_THRESHOLD`, `FATIGUE_ALERT_THRESHOLD`, `SLEEP_CLOSURE_S`, `MICROSLEEP_CONTEXT_S` (in `acuity/utils/constants.py`).

## Context

No standard covers fatigue detection at a desk. The nearest ones are automotive: the EU's driver drowsiness and attention warning rules [DDAW] and Euro NCAP's driver-engagement protocol [Euro NCAP]. Neither applies to a desktop app, and DDAW was written for systems that read the vehicle, not the face. Both still define what a drowsiness warning is aimed at and how such a system is validated, and Acuity's PERCLOS thresholds are borrowed from driving research. This ADR records where Acuity departs from those sources after v0.2, so the gaps are written down, not forgotten. The reasoning behind each gate stays in ADRs 0001–0004.

## Departures still open

### PERCLOS is not P80

The standard PERCLOS, P80, is the share of time the eyes are at least 80 % closed, over intervals of 1 minute or more [FHWA 1998] [Wierwille 1994]. Acuity's PERCLOS counts a frame as closed when EAR falls under the blink threshold, which is about 30 % closed, over 30 s. The resting closed fraction of each session ranges 0.053–0.305 (private corpus, n=1; ADR 0001), while Wierwille counts P80 below 0.075 as awake.

So the two PERCLOS thresholds come from a different quantity, or from no source at all:

- **The 0.15 gate** (`PERCLOS_GATE`) is the "drowsy" line in Wierwille and Ellsworth's 1994 NHTSA report: awake below 0.075, questionable from 0.075 to 0.15, drowsy above 0.15 [Wierwille 1994]. The report took these lines from earlier work by the same group, drawn by inspecting the data against each subject's driving in a simulator. It is a driving criterion, not a clinical one, and it was set on P80.
- **The 0.40 ramp ceiling** (`PERCLOS_SIGNAL_SATURATION`) has no source. No severe-drowsiness PERCLOS level appears in the FHWA, NHTSA or Carnegie Mellon reports [FHWA 1998] [Wierwille 1994] [Ayoob 2005]. The nearest figure is a clipping value: the highest PERCLOS in Wierwille's validation data was about 0.45. What the value rests on instead is in ADR 0004.

A later v0.2 change moves PERCLOS to the microsleep "shut" level (about 65 % closed) over 1 minute, the nearest a webcam measure gets to P80, and updates this section. Even then, Acuity's PERCLOS will be close to P80, not the same measure.

### The tiers map to no sleepiness scale

DDAW requires a warning once drowsiness reaches 8 or more on the Karolinska Sleepiness Scale (KSS), and allows one at 7 [DDAW, Annex I Part 1 §3.3.1]. Euro NCAP requires detection of a driver reaching KSS above 7 at the latest, or an equivalent metric [Euro NCAP §1.3]. Acuity's warning and alert tiers are tied to no KSS level and to no other reference scale: they are thresholds on a score whose weights are a literature ranking, not a fit (ADR 0004). No source sets a threshold on such a score or a rule for how long it must hold.

v0.2 adds an opt-in sleepiness rating on the KSS, asked at each rest and at session end. It is the reference the tiers can be checked against. Until they are, a warning says the eye signals crossed Acuity's own line, not that the user reached any KSS level.

### Validation is far below the EU bar

DDAW's validation requires [DDAW, Annex I Part 2]:

- at least 10 participants, none involved in development, who match the target users;
- at least one true positive or false negative from each, and at least 10 in total;
- day and night conditions;
- a KSS rating about every 5 minutes, with a warning counted as a true positive when the rating before or after it is 7 or more;
- mean sensitivity per participant above 40 %, with the lower bound of the 90 % confidence interval above 20 %.

Euro NCAP also asks for coverage of ages 16 to 80, skin types Fitzpatrick 1 to 6, eyelid openings of 6 to 12 mm, and clear glasses [Euro NCAP §1.1.1].

Acuity's evidence is one subject on one camera (private corpus, n=1). Recall for warnings, microsleep and sleep is unmeasured (ADRs 0001 and 0003). The thresholds that are absolute rather than relative to the user's baseline, such as the 0.72 blink confirmation (ADR 0001), have seen none of the range Euro NCAP asks for. The sleepiness rating gives one rating per focus block, not one every 5 minutes, and only from users who opt in on their own machines. It is a reference for tuning, not a validation study.

DDAW defines false positives but sets no limit on them: it accepts a system on sensitivity alone. At a desk a false alert breaks a focus block (ADR 0001), so a validation of Acuity would report false alerts per hour as well as sensitivity.

### A webcam cannot track gaze or pupils

The commercial PERCLOS monitor Carnegie Mellon describes found the pupils with near-infrared illumination at 850 and 950 nm [Ayoob 2005]. An ordinary webcam gives Acuity eyelid landmarks, not gaze or pupils, so looking down and closing the eyes are not measured separately.

EAR is a 2-D ratio, so a lid lowered by looking down looks like a lid closing. Soukupová found that EAR misreads a look at the keyboard as closed eyes, and judged PERCLOS unsuitable for someone working at a laptop for that reason [Soukupová 2016]. ADR 0001 measured the case: with the head level and the eyes on the keyboard, the eye opening fell to 13 % of open, close to the 5–10 % that genuine closures reach.

The guards cover part of it. The pitch gate catches a lowered head (ADR 0002), and the blink confirmation keeps a lowered gaze out of microsleep and sleep (ADR 0001). Nothing covers PERCLOS or the blink counts, so reading on paper and glancing at the keyboard count as closure there. At a desk these are the most common postures.

A later v0.2 change tries a looking-down guard built on the face model's look-down blendshapes, and ships it only if the data separates looking down from closing. Either way, the result is recorded here. A guard would infer gaze from the eye's appearance; it would still not measure it.

The webcam's frame rate also limits blink timing. At about 15 FPS (ADR 0002) a frame lasts 67 ms, and a typical 250 ms blink [Soukupová 2016] spans 3 or 4 frames. Blink duration is therefore judged as a ratio to the user's own baseline, which shares the same rounding (ADR 0003), not in absolute milliseconds.

## Departures kept on purpose

- **Sleep alerts at 5 s** of shut eyes (`SLEEP_CLOSURE_S`). Euro NCAP defines sleep as a closure of at least 3 s and tests at 3 s [Euro NCAP §1.3] [SD 202 §4.1.2]. At a desk a missed microsleep costs little, and deliberate eye rests are common (ADR 0001).
- **A microsleep needs fatigue context** (`MICROSLEEP_CONTEXT_S`). Euro NCAP lets a system use prior drowsiness as an extra input [Euro NCAP]. Its default test, though, is a deliberate closure of up to 4 s by an alert driver [SD 202 §4.1.2.2], which Acuity withholds.

## Consequences

- The code comments on `PERCLOS_GATE` and `PERCLOS_SIGNAL_SATURATION` claim no more than the sources above.
- No tier, gate or weight can be called validated until the sleepiness ratings have been checked against it, and then only for the people who gave them.

## Sources

- **[DDAW]** Commission Delegated Regulation (EU) 2021/1341 of 23 April 2021, supplementing Regulation (EU) 2019/2144 on driver drowsiness and attention warning systems. OJ L 292, 16.8.2021, pp. 4–19. https://eur-lex.europa.eu/eli/reg_del/2021/1341/oj/eng
- **[Euro NCAP]** Euro NCAP, *Safe Driving – Driver Engagement Protocol*, v1.2. https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf
- **[SD 202]** Euro NCAP, *Technical Bulletin SD 202 – Driver Monitoring Test Procedure*, v1.2. https://cdn.euroncap.com/cars/assets/SD_202_Driver_Monitoring_Test_Procedure_v1_2_d3420cb629.pdf
- **[FHWA 1998]** FHWA Office of Motor Carriers, *PERCLOS: A Valid Psychophysiological Measure of Alertness As Assessed by Psychomotor Vigilance*, TechBrief FHWA-MCRT-98-006, October 1998. https://rosap.ntl.bts.gov/view/dot/113
- **[Wierwille 1994]** Wierwille W. W., Ellsworth L. A., *Research on Vehicle-Based Driver Status/Performance Monitoring; Development, Validation, and Refinement of Algorithms for Detection of Driver Drowsiness*, NHTSA DOT HS 808 247, December 1994. https://rosap.ntl.bts.gov/view/dot/2578
- **[Ayoob 2005]** Ayoob E., Grace R., Steinfeld A., *Driver-Vehicle-Interface (DVI) Development of a Drowsy Driver Detection and Warning System for Commercial Vehicles*, CMU-RI-TR-05-46, Carnegie Mellon University, September 2005. https://publications.ri.cmu.edu/storage/publications/pub_files/pub4/ayoob_ellen_m_2005_1/ayoob_ellen_m_2005_1.pdf
- **[Soukupová 2016]** Soukupová T., *Eye Blink Detection Using Facial Landmarks*, diploma thesis CTU-CMP-2016-05, Czech Technical University in Prague, 2016. https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-TR-2016-05.pdf
