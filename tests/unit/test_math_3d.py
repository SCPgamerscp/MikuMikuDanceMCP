"""3D maths: MMD's YXZ Euler order, Bezier interpolation, quaternion blending.

Sign and order conventions are where MMD integrations usually go wrong, so the
expected values here are stated explicitly rather than derived from the code.
"""

from __future__ import annotations

import math

import pytest

from mmd_mcp.core import math_3d as m


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------


def test_vector_basics():
    assert m.vec_add((1, 2, 3), (4, 5, 6)) == (5, 7, 9)
    assert m.vec_sub((4, 5, 6), (1, 2, 3)) == (3, 3, 3)
    assert m.vec_scale((1, 2, 3), 2) == (2, 4, 6)
    assert m.vec_dot((1, 0, 0), (0, 1, 0)) == 0
    assert m.vec_cross((1, 0, 0), (0, 1, 0)) == (0, 0, 1)
    assert m.vec_length((3, 4, 0)) == pytest.approx(5.0)
    assert m.vec_distance((0, 0, 0), (0, 3, 4)) == pytest.approx(5.0)


def test_normalize_of_zero_is_safe():
    """A zero-length direction must not raise -- gaze targets can coincide."""
    assert m.vec_normalize((0, 0, 0)) == (0.0, 0.0, 0.0)


def test_lerp_endpoints_are_exact():
    assert m.vec_lerp((0, 0, 0), (10, 20, 30), 0.0) == (0, 0, 0)
    assert m.vec_lerp((0, 0, 0), (10, 20, 30), 1.0) == (10, 20, 30)
    assert m.vec_lerp((0, 0, 0), (10, 20, 30), 0.5) == (5, 10, 15)


# ---------------------------------------------------------------------------
# Quaternions
# ---------------------------------------------------------------------------


def test_euler_roundtrip_is_exact():
    for euler in [(0, 0, 0), (30, 45, 10), (-15, 90, 5), (12.5, -33.25, 47.75)]:
        q = m.quat_from_euler(*euler)
        back = m.quat_to_euler(q)
        assert back == pytest.approx(euler, abs=1e-4)


def test_quaternion_is_normalized_and_xyzw_ordered():
    q = m.quat_from_euler(0, 90, 0)
    assert len(q) == 4
    assert sum(c * c for c in q) == pytest.approx(1.0, abs=1e-9)
    # A pure yaw lives on the Y axis, so x and z stay zero and w = cos(45deg).
    assert q[0] == pytest.approx(0.0, abs=1e-9)
    assert q[2] == pytest.approx(0.0, abs=1e-9)
    assert q[3] == pytest.approx(math.cos(math.radians(45)), abs=1e-6)


def test_axis_angle_roundtrip():
    q = m.quat_from_axis_angle((0, 1, 0), 60)
    axis, angle = m.quat_to_axis_angle(q)
    assert axis == pytest.approx((0, 1, 0), abs=1e-6)
    assert angle == pytest.approx(60.0, abs=1e-4)


def test_rotating_a_vector_matches_the_hand_computed_result():
    q = m.quat_from_axis_angle((0, 1, 0), 90)
    # +Z rotated 90deg about +Y in MMD's left-handed frame lands on an axis.
    rotated = m.quat_rotate_vector(q, (0, 0, 1))
    assert abs(rotated[0]) == pytest.approx(1.0, abs=1e-6)
    assert rotated[1] == pytest.approx(0.0, abs=1e-6)
    assert rotated[2] == pytest.approx(0.0, abs=1e-6)


def test_quat_multiply_is_not_commutative_but_identity_works():
    a = m.quat_from_euler(30, 0, 0)
    b = m.quat_from_euler(0, 40, 0)
    identity = (0.0, 0.0, 0.0, 1.0)
    assert m.quat_multiply(a, identity) == pytest.approx(a, abs=1e-9)
    assert m.quat_multiply(a, b) != pytest.approx(m.quat_multiply(b, a), abs=1e-6)


def test_conjugate_undoes_a_rotation():
    q = m.quat_from_euler(25, -40, 15)
    combined = m.quat_multiply(q, m.quat_conjugate(q))
    assert combined == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-9)


def test_angle_between_is_in_degrees():
    a = m.quat_from_axis_angle((0, 1, 0), 0)
    b = m.quat_from_axis_angle((0, 1, 0), 45)
    assert m.quat_angle_between(a, b) == pytest.approx(45.0, abs=1e-4)


def test_slerp_is_constant_angular_velocity():
    a = m.quat_from_axis_angle((0, 1, 0), 0)
    b = m.quat_from_axis_angle((0, 1, 0), 90)
    mid = m.quat_slerp(a, b, 0.5)
    assert m.quat_angle_between(a, mid) == pytest.approx(45.0, abs=1e-3)
    assert m.quat_angle_between(mid, b) == pytest.approx(45.0, abs=1e-3)


def test_slerp_takes_the_short_way_round():
    """Opposite-hemisphere quaternions must not spin the long way."""
    a = m.quat_from_axis_angle((0, 1, 0), 10)
    b = tuple(-c for c in m.quat_from_axis_angle((0, 1, 0), 30))
    mid = m.quat_slerp(a, b, 0.5)
    assert m.quat_angle_between(a, mid) < 15.0


def test_nlerp_is_cheaper_but_still_close_to_slerp():
    a = m.quat_from_axis_angle((1, 0, 0), 0)
    b = m.quat_from_axis_angle((1, 0, 0), 60)
    s = m.quat_slerp(a, b, 0.5)
    n = m.quat_nlerp(a, b, 0.5)
    assert m.quat_angle_between(s, n) < 1.0


def test_look_rotation_points_forward():
    q = m.quat_look_rotation((0, 0, 1))
    assert q == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)


def test_matrix_roundtrip():
    q = m.quat_from_euler(20, 35, -10)
    assert m.matrix_to_quat(m.quat_to_matrix(q)) == pytest.approx(q, abs=1e-6)


def test_swing_twist_decomposition_recombines():
    q = m.quat_from_euler(20, 35, -10)
    swing, twist = m.quat_swing_twist(q, (0, 1, 0))
    assert m.quat_angle_between(m.quat_multiply(swing, twist), q) < 1e-3


def test_scale_angle_halves_the_rotation():
    q = m.quat_from_axis_angle((0, 0, 1), 80)
    half = m.quat_scale_angle(q, 0.5)
    _, angle = m.quat_to_axis_angle(half)
    assert angle == pytest.approx(40.0, abs=1e-3)


# ---------------------------------------------------------------------------
# Interpolation / easing
# ---------------------------------------------------------------------------


def test_bezier_endpoints_and_monotonicity():
    assert m.bezier_evaluate(20, 20, 107, 107, 0.0) == pytest.approx(0.0, abs=1e-6)
    assert m.bezier_evaluate(20, 20, 107, 107, 1.0) == pytest.approx(1.0, abs=1e-6)
    values = [m.bezier_evaluate(20, 20, 107, 107, t / 20) for t in range(21)]
    assert values == sorted(values)


def test_linear_bezier_is_the_identity():
    """MMD's linear handles (20,20,107,107) are *not* linear; 0/127 are."""
    for t in (0.1, 0.35, 0.5, 0.9):
        assert m.bezier_evaluate(0, 0, 127, 127, t) == pytest.approx(t, abs=1e-3)


def test_ease_in_starts_slower_than_linear():
    assert m.apply_easing("ease_in", 0.25) < 0.25
    assert m.apply_easing("ease_out", 0.25) > 0.25
    assert m.apply_easing("linear", 0.25) == pytest.approx(0.25, abs=1e-3)


def test_easing_presets_are_in_the_mmd_0_127_domain():
    for name in ("linear", "ease_in", "ease_out", "ease_in_out"):
        preset = m.easing_preset(name)
        assert len(preset) == 4
        assert all(0 <= v <= 127 for v in preset)


def test_unknown_easing_names_are_rejected_with_alternatives():
    with pytest.raises(KeyError) as excinfo:
        m.easing_preset("swoosh")
    assert "ease_in_out" in str(excinfo.value)


def test_frame_and_second_conversions():
    assert m.seconds_to_frames(2.0, fps=30) == 60
    assert m.frames_to_seconds(60, fps=30) == pytest.approx(2.0)
    assert m.normalized_time(15, 0, 30) == pytest.approx(0.5)
    # Degenerate ranges must not divide by zero.
    assert m.normalized_time(5, 5, 5) in (0.0, 1.0)


def test_clamp():
    assert m.clamp(5, 0, 1) == 1
    assert m.clamp(-5, 0, 1) == 0
    assert m.clamp(0.5, 0, 1) == 0.5


# ---------------------------------------------------------------------------
# Cleanup helpers
# ---------------------------------------------------------------------------


def test_detect_rotation_jumps_finds_the_gimbal_flip():
    series = [
        m.quat_from_euler(0, 0, 0),
        m.quat_from_euler(0, 10, 0),
        m.quat_from_euler(0, 175, 0),   # the flip
        m.quat_from_euler(0, 180, 0),
    ]
    assert 2 in m.detect_rotation_jumps(series, threshold_deg=90.0)


def test_smoothing_reduces_jitter_without_moving_the_endpoints():
    jittery = [
        m.quat_from_euler(0, 0, 0),
        m.quat_from_euler(0, 12, 0),
        m.quat_from_euler(0, -6, 0),
        m.quat_from_euler(0, 14, 0),
        m.quat_from_euler(0, 4, 0),
    ]
    smoothed = m.smooth_quaternion_series(jittery, window=3)
    assert len(smoothed) == len(jittery)

    def total_variation(series):
        return sum(
            m.quat_angle_between(series[i], series[i + 1]) for i in range(len(series) - 1)
        )

    assert total_variation(smoothed) < total_variation(jittery)
    assert smoothed[0] == pytest.approx(jittery[0], abs=1e-6)
    assert smoothed[-1] == pytest.approx(jittery[-1], abs=1e-6)


def test_smoothing_an_empty_or_single_series_is_a_no_op():
    assert m.smooth_quaternion_series([]) == []
    single = [m.quat_from_euler(0, 30, 0)]
    assert m.smooth_quaternion_series(single) == single
