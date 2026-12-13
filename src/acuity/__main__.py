# Runs the app: `python -m acuity`, and the release build's entry script.
# ─────────────────────────────────────────────────────────────────
# PyInstaller needs a script to freeze, not a console-script entry
# point, so packaging/acuity.spec points here.  It does the same as
# the installed `acuity` command.
#
# Thread: GUI (the main thread; app.main() runs the Qt event loop).
# ─────────────────────────────────────────────────────────────────
import sys

from acuity.app import main

sys.exit(main())
