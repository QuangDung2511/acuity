# Tests for circular (angular) math helpers.
# ─────────────────────────────────────────────────────────────────
# Regression coverage for the head-pose wraparound defect: pitch
# decomposes to ≈ ±180° for a user facing the camera, so every
# small head movement crossed the wrap boundary and plain
# arithmetic reported it as a ~360° swing.
# ─────────────────────────────────────────────────────────────────
from __future__ import annotations

import numpy as np
import pytest

from acuity.utils.angles import (
    circular_median_deg,
    ema_angle_deg,
    matrix_to_pitch_yaw_deg,
    wrap_deg,
)

# ── wrap_deg ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, expected",
    [
        (0.0, 0.0),
        (10.0, 10.0),
        (-10.0, -10.0),
        (179.0, 179.0),
        (-180.0, -180.0),
        (180.0, -180.0),  # half-open range [-180, 180)
        (354.0, -6.0),
        (-354.0, 6.0),
        (720.0, 0.0),
        (-359.0, 1.0),
    ],
)
def test_wrap_deg_maps_into_half_open_range(raw, expected):
    assert wrap_deg(raw) == pytest.approx(expected, abs=1e-9)


def test_wrap_deg_output_always_in_range():
    for raw in np.linspace(-1080.0, 1080.0, 4001):
        assert -180.0 <= wrap_deg(raw) < 180.0


def test_wrap_deg_recovers_true_delta_across_boundary():
    """The original defect: baseline −176°, head at +178°.

    The real movement is 6°; naive subtraction reports −354°, which
    trips the 25° EAR gate, the 8° nod threshold and the 50° pose
    tolerance all at once.
    """
    baseline, current = -176.0, 178.0
    assert baseline - current == pytest.approx(-354.0)  # the bug
    assert wrap_deg(baseline - current) == pytest.approx(6.0)


# ── circular_median_deg ─────────────────────────────────────────


def test_circular_median_matches_plain_median_away_from_boundary():
    samples = [-4.0, -5.0, -5.5, -6.0, -5.2]
    assert circular_median_deg(samples) == pytest.approx(float(np.median(samples)), abs=1e-6)


def test_circular_median_survives_the_wrap_boundary():
    """Samples straddling ±180° must not collapse toward 0°."""
    samples = [179.0, -179.0, 178.0, -178.0, 180.0]
    assert float(np.median(samples)) == pytest.approx(178.0)  # plain median
    assert abs(circular_median_deg(samples)) == pytest.approx(180.0, abs=2.0)


def test_circular_median_is_outlier_resistant():
    samples = [-5.0] * 20 + [120.0, -140.0]
    assert circular_median_deg(samples) == pytest.approx(-5.0, abs=1.0)


def test_circular_median_single_sample():
    assert circular_median_deg([42.0]) == pytest.approx(42.0)


def test_circular_median_rejects_empty():
    with pytest.raises(ValueError):
        circular_median_deg([])


# ── ema_angle_deg ───────────────────────────────────────────────


def test_ema_angle_matches_linear_blend_away_from_boundary():
    assert ema_angle_deg(10.0, 20.0, 0.4) == pytest.approx(14.0, abs=1e-9)


def test_ema_angle_takes_short_arc_across_boundary():
    """A linear EMA sweeps the long way through 0°, injecting
    excursions far larger than any real head movement."""
    smoothed = ema_angle_deg(-179.0, 179.0, 0.4)
    # True movement is 2°; the step must stay within it.
    assert abs(wrap_deg(smoothed - (-179.0))) <= 2.0
    assert abs(smoothed) > 175.0  # stayed near the boundary


def test_ema_angle_converges_without_excursion():
    smoothed = -179.0
    for _ in range(25):
        smoothed = ema_angle_deg(smoothed, 179.0, 0.4)
        assert abs(smoothed) > 170.0  # never sweeps through 0°
    assert wrap_deg(smoothed - 179.0) == pytest.approx(0.0, abs=1.0)


def test_ema_angle_output_always_in_range():
    smoothed = 0.0
    for target in (170.0, -170.0, 179.9, -179.9, 5.0):
        for _ in range(10):
            smoothed = ema_angle_deg(smoothed, target, 0.3)
            assert -180.0 <= smoothed < 180.0


# ── matrix_to_pitch_yaw_deg ─────────────────────────────────────
# The face landmarker's transformation matrix maps the canonical face
# (looking along +Z, +Y up) into camera space.  Matrices below are built
# from explicit rotations about the camera axes, independently of the
# decomposition under test.


def _rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def _transform(rotation: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """A 4x4 face transform: rotation, uniform scale, a typical translation."""
    m = np.eye(4)
    m[:3, :3] = rotation * scale
    m[:3, 3] = [2.0, -3.0, -45.0]  # face ~45 cm in front of the camera
    return m


def test_matrix_angles_read_zero_for_a_face_looking_into_the_camera():
    pitch, yaw = matrix_to_pitch_yaw_deg(_transform(np.eye(3)))
    assert pitch == pytest.approx(0.0, abs=1e-9)
    assert yaw == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("pitch_up, yaw", [(20.0, 0.0), (-35.0, 0.0), (0.0, 30.0), (0.0, -60.0)])
def test_matrix_angles_round_trip_single_axis_turns(pitch_up, yaw):
    """Looking up tips the face's forward axis toward +Y (a negative turn
    about X); turning toward the image right tips it toward +X (a
    positive turn about Y).  The decomposition must read back the angle
    that built the matrix, with up and image-right positive."""
    rotation = _rot_y(yaw) @ _rot_x(-pitch_up)
    pitch, yaw_read = matrix_to_pitch_yaw_deg(_transform(rotation))
    assert pitch == pytest.approx(pitch_up, abs=1e-6)
    assert yaw_read == pytest.approx(yaw, abs=1e-6)


def test_matrix_angles_round_trip_combined_turn_with_tilt_and_scale():
    """A turned, nodded and tilted face, with the landmarker's metric
    scale folded into the matrix, still reads back its pitch and yaw."""
    rotation = _rot_y(25.0) @ _rot_x(-15.0) @ _rot_z(30.0)
    pitch, yaw = matrix_to_pitch_yaw_deg(_transform(rotation, scale=1.7))
    assert pitch == pytest.approx(15.0, abs=1e-6)
    assert yaw == pytest.approx(25.0, abs=1e-6)


def test_matrix_angles_ignore_a_sideways_tilt():
    """Leaning sideways rolls the head about the camera axis.  The face
    still points at the screen, so pitch and yaw must stay at zero: a
    lean is not a look down."""
    pitch, yaw = matrix_to_pitch_yaw_deg(_transform(_rot_z(40.0)))
    assert pitch == pytest.approx(0.0, abs=1e-9)
    assert yaw == pytest.approx(0.0, abs=1e-9)


def test_matrix_pitch_never_lands_on_the_wrap_boundary():
    """The solvePnP decomposition read a frontal face as about -167°
    (the mirror solution).  Pitch from the matrix is bounded to ±90°, so
    a near-frontal face can never sit next to ±180°."""
    for nod in np.linspace(-80.0, 80.0, 33):
        pitch, _ = matrix_to_pitch_yaw_deg(_transform(_rot_x(nod) @ _rot_z(nod / 2)))
        assert -90.0 <= pitch <= 90.0
        assert pitch == pytest.approx(-nod, abs=1e-6)
