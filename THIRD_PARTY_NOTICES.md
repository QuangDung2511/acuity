# Third-party notices

Acuity is MIT-licensed. It depends on, and release builds bundle, the components below under their own licences.

| Component | Licence | Notes |
|---|---|---|
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) and its Face Landmarker / Pose Landmarker models (`assets/models/*.task`) | Apache-2.0 | Model files redistributed unmodified |
| [Qt](https://www.qt.io/) via [PySide6](https://doc.qt.io/qtforpython-6/) | LGPL-3.0 | Dynamically linked; release builds ship the Qt libraries as separate, replaceable files |
| [OpenCV](https://opencv.org/) (`opencv-python`) | Apache-2.0 | |
| [pyqtgraph](https://www.pyqtgraph.org/) | MIT | |
| [NumPy](https://numpy.org/) | BSD-3-Clause | |

The Windows release build is one folder, not a single executable: the Qt DLLs sit in `_internal/PySide6/` as separate files you can replace with your own build of the same Qt version.

The release build also bundles Python itself (PSF licence) and the packages the components above pull in (MediaPipe brings matplotlib, Pillow, sounddevice with PortAudio, absl-py, flatbuffers and others). Where the licence texts are in a release build:

- `LICENSE` and this file: next to `Acuity.exe`;
- `licenses/`: the LGPL-3.0 and GPL-3.0 texts (the PySide6 wheels do not carry them) and Python's licence;
- `_internal/<package>.dist-info/`: each bundled package's own licence files.
