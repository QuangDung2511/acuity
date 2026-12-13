# PyInstaller spec for the Windows release build (one-folder, windowed).
# ─────────────────────────────────────────────────────────────────
# Build from the repo root, with the package installed (not editable)
# from constraints.txt, as .github/workflows/release.yml does:
#   pyinstaller --noconfirm packaging/acuity.spec
# Output: dist/Acuity/ (Acuity.exe plus _internal/).
#
# Design:
#   • One-folder, not one-file: the Qt DLLs stay separate, replaceable
#     files, as the LGPL note in THIRD_PARTY_NOTICES.md promises, and
#     start-up skips the one-file unpack to a temp folder.
#   • Models and sounds go to _internal/assets, where
#     acuity.system.assets.assets_dir() looks in a frozen build.
#   • MediaPipe loads its native library (mediapipe/tasks/c/
#     libmediapipe.dll) through ctypes at first use, which PyInstaller
#     cannot see: without it the build starts but calibration fails.
#   • The style sheets are package data of acuity.ui.styles, which
#     PyInstaller does not collect on its own.
#   • The metadata of every dependency, direct or pulled in by one
#     (MediaPipe brings matplotlib, Pillow, sounddevice and more), is
#     copied, so its licence files ship in _internal/<name>.dist-info
#     without a hand-kept list to fall out of date.  LICENSE and
#     THIRD_PARTY_NOTICES.md sit next to Acuity.exe (the workflow
#     copies them there).
# ─────────────────────────────────────────────────────────────────
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

ROOT = Path(SPECPATH).parent  # noqa: F821 (SPECPATH is set by PyInstaller)

datas = [
    (str(ROOT / "assets" / "models"), "assets/models"),
    (str(ROOT / "assets" / "sounds"), "assets/sounds"),
    *collect_data_files("acuity.ui.styles"),
]
# Acuity's dependencies, and theirs: their licence files ship with them.
datas += copy_metadata("acuity", recursive=True)

a = Analysis(  # noqa: F821
    [str(ROOT / "src" / "acuity" / "__main__.py")],
    binaries=collect_dynamic_libs("mediapipe"),
    datas=datas,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="Acuity",
    console=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Acuity")  # noqa: F821
