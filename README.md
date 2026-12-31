# Acuity

A desktop focus companion that watches you through your webcam during focus sessions and tells you when you show signs of fatigue or drift away from your work.

> **Status: early release.** Windows only for now; macOS and Linux builds come later.

## What it does

- **Fatigue:** warns on signs of tiredness (eyelid closure over time, slow blinks, yawning), and alerts on sleep or a microsleep.
- **Distraction:** notices when you switch to an app or site you haven't marked as focus work. Looking down at notes or turning your head never counts.
- **Sessions:** structured focus/rest cycles, a short calibration at the start of each focus block, and an Insights tab comparing events per focus hour.

## Download and install (Windows)

1. Download `Acuity-<version>-windows-x64.zip` from the [Releases page](https://github.com/QuangDung2511/acuity/releases/latest).
2. Unzip it anywhere you can write to, for example your Downloads or Documents folder. Keep the `Acuity` folder together: `Acuity.exe` needs the `_internal` folder next to it.
3. Run `Acuity\Acuity.exe`.

There is no installer. To uninstall, delete the `Acuity` folder, and the data folder described under Privacy if you want your history gone too.

### "Windows protected your PC"

The first time you run it, Windows SmartScreen will probably show a blue **"Windows protected your PC"** box. That is because the build is **not code-signed**: signing certificates cost money every year, and SmartScreen warns about any unsigned app that few people have downloaded yet. It is not a virus detection.

To run it anyway, click **More info**, then **Run anyway**. Windows remembers the choice for that copy.

If you would rather not trust a prebuilt binary, the source is all here: install Python 3.13 and run it from a checkout (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Privacy

- **Everything runs on your computer.** Acuity makes no network calls. Video frames are analysed in memory and never saved.
- **What is stored** (in your user data folder, e.g. `%APPDATA%\Acuity` on Windows):
  - a local database of sessions, focus blocks, rests and detected events (type, time, the detector's reason, and your rating if you give one);
  - if you turn on "Ask me how sleepy I was at each rest", your 1–9 sleepiness rating for each focus block and when you were asked;
  - for window tracking, the *app name* only (e.g. `chrome.exe`). Window titles are never stored unless you turn on "log window titles";
  - in debug mode only, per-frame numeric measurements (eye openness, head angles, scores) as CSV. These contain no images.
- Delete that folder and every trace of Acuity's data is gone.

## Caveat: tuned on one person (n=1)

Every detection threshold was tuned on **one person, one camera and one desk**. Calibration makes each threshold relative to *your* resting baseline, which helps, but different faces, glasses, lighting and camera angles will behave differently. Expect false alarms and misses until you check it on yourself (next section).

## Check its accuracy on yourself

Turn on **Settings → "Ask me to rate alerts at each rest"**. At each rest, and at the end of a session, Acuity lists the alerts from the block you just finished and asks whether each one was right or a false alarm. Once a detector has at least five ratings, the Insights tab shows its precision for you.

If a detector is consistently wrong for you, please open an issue with the precision figure and your setup (camera position, glasses, lighting). Ratings stay on your machine unless you choose to share them.

## Licence

MIT. See [LICENSE](LICENSE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for bundled components.
