# Modal dialog - sleepiness rating: how sleepy the user was in the block just ended.
# ─────────────────────────────────────────────────────────────────
# Public API:
#   SleepinessRatingDialog(parent)
#   .rating() -> int | None   the point clicked, 1–9; None when skipped
#
#   Usage:
#     asked_at = datetime.now().isoformat(timespec="seconds")
#     dialog = SleepinessRatingDialog(parent=self)
#     if dialog.exec() == QDialog.DialogCode.Accepted:
#         queries.save_sleepiness_rating(block_id, dialog.rating(), asked_at)
#
# The rating is the user's own answer on the 9-point Karolinska
# Sleepiness Scale (Åkerstedt & Gillberg 1990).  It is the reference
# the fatigue model is judged against, not an input to it.  Every
# point shows the scale's verbal anchor, the even ones too, so the
# answers stay comparable with other KSS data.
# MainWindow opens it at each rest and at session end when the
# ask_sleepiness_rating setting is on, before the event review.
# One click on a point is the whole answer, so it never gets in the
# way of the rest.  Skip saves nothing: no answer is better than a
# guess.
#
# Thread: GUI.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from acuity.utils.logger import get_logger

log = get_logger(__name__)

# The scale's verbal anchors, point 1 to 9.
_KSS_ANCHORS = (
    "Extremely alert",
    "Very alert",
    "Alert",
    "Rather alert",
    "Neither alert nor sleepy",
    "Some signs of sleepiness",
    "Sleepy but no effort to keep awake",
    "Sleepy, some effort to keep awake",
    "Extremely sleepy, fighting sleep",
)


class SleepinessRatingDialog(QDialog):
    """Asks for one point on the sleepiness scale.

    A point (Accepted) → ``rating()`` is that point, 1–9.
    Skip (Rejected)    → ``rating()`` is None; Escape and the close
                         button also skip.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sleepiness Rating")
        self.setModal(True)
        self.setMinimumWidth(380)
        self._rating: int | None = None
        self._build_ui()
        log.debug("SleepinessRatingDialog created.")

    # ── Layout ─────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(6)
        root.setContentsMargins(24, 24, 24, 20)

        heading = QLabel("How sleepy were you?")
        heading.setProperty("heading", True)
        root.addWidget(heading)

        intro = QLabel("In the focus block that just ended. Click the line that fits best.")
        intro.setProperty("secondary", True)
        intro.setWordWrap(True)
        root.addWidget(intro)
        root.addSpacing(6)

        for point, anchor in enumerate(_KSS_ANCHORS, start=1):
            button = QPushButton(f"{point}  {anchor}")
            button.setStyleSheet("text-align: left;")  # reads as a list, not a toolbar
            # Never the default, so a stray Enter skips instead of
            # answering 1 for the user.
            button.setAutoDefault(False)
            button.clicked.connect(lambda _checked=False, p=point: self._answer(p))
            root.addWidget(button)

        # ── Buttons ───────────────────────────────────────────────
        root.addSpacing(6)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        skip_btn = QPushButton("Skip")
        skip_btn.setObjectName("sleepinessRatingSkipBtn")
        skip_btn.setDefault(True)
        skip_btn.clicked.connect(self.reject)
        btn_row.addWidget(skip_btn)
        root.addLayout(btn_row)

    # ── Result ─────────────────────────────────────────────────────

    def _answer(self, point: int) -> None:
        self._rating = point
        self.accept()

    def rating(self) -> int | None:
        """Return the point clicked (1–9), or None when skipped."""
        return self._rating
