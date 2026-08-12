"""Inverse kinematics: CCD chains, the analytic two-bone solver, gaze splitting."""

from __future__ import annotations

import math

import pytest

from mmd_mcp.core import ik_solver as ik
from mmd_mcp.core.math_3d import quat_rotate_vector, quat_to_euler, vec_distance


# ---------------------------------------------------------------------------
# Chain construction
# ---------------------------------------------------------------------------


def test_build_chain_and_reach():
    chain = ik.build_chain([
        ("左足", (0.9, 8.0, 0.0)),
        ("左ひざ", (0.9, 4.2, 0.0)),
        ("左足首", (0.9, 1.2, 0.0)),
    ])
    assert [j.name for j in chain] == ["左足", "左ひざ", "左足首"]
    # 3.8 + 3.0 segment lengths
    assert ik.chain_reach(chain) == pytest.approx(6.8, abs=1e-4)


def test_known_bones_get_anatomical_limits():
    chain = ik.build_chain([("左ひざ", (0.9, 4.2, 0.0)), ("左足首", (0.9, 1.2, 0.0))])
    knee = chain[0]
    assert knee.limit_min is not None or knee.limit_max is not None


# ---------------------------------------------------------------------------
# CCD
# ---------------------------------------------------------------------------


def test_ccd_reaches_a_target_inside_the_chain_reach():
    chain = ik.build_chain(
        [
            ("肩", (0.0, 15.0, 0.0)),
            ("腕", (2.0, 15.0, 0.0)),
            ("ひじ", (4.0, 15.0, 0.0)),
            ("手首", (6.0, 15.0, 0.0)),
        ],
        apply_default_limits=False,
    )
    target = (3.0, 12.0, 1.0)
    result = ik.solve_ccd(chain, target, tolerance=0.01)

    assert result.reachable
    assert result.converged
    assert result.error < 0.05
    assert vec_distance(result.end_effector, target) < 0.05
    assert result.iterations >= 1
    assert set(result.rotations) <= {"肩", "腕", "ひじ", "手首"}


def test_ccd_reports_an_unreachable_target_instead_of_flailing():
    chain = ik.build_chain(
        [("腕", (0.0, 15.0, 0.0)), ("ひじ", (2.0, 15.0, 0.0)), ("手首", (4.0, 15.0, 0.0))],
        apply_default_limits=False,
    )
    result = ik.solve_ccd(chain, (100.0, 100.0, 100.0))

    assert result.reachable is False
    assert result.notes  # explains that the chain was stretched toward the target
    # It should still aim at the target rather than give up entirely.
    assert result.end_effector != (0.0, 0.0, 0.0)


def test_ccd_respects_the_max_step_limit():
    chain = ik.build_chain(
        [("腕", (0.0, 0.0, 0.0)), ("ひじ", (1.0, 0.0, 0.0)), ("手首", (2.0, 0.0, 0.0))],
        apply_default_limits=False,
    )
    tiny_step = ik.solve_ccd(chain, (0.0, 2.0, 0.0), max_iterations=1, max_step_deg=1.0)
    big_step = ik.solve_ccd(chain, (0.0, 2.0, 0.0), max_iterations=1, max_step_deg=90.0)
    assert tiny_step.error > big_step.error


def test_ccd_result_serializes():
    chain = ik.build_chain([("腕", (0, 0, 0)), ("手首", (2, 0, 0))], apply_default_limits=False)
    payload = ik.solve_ccd(chain, (1.0, 1.0, 0.0)).to_dict()
    assert {"error", "converged", "reachable", "rotations"} <= set(payload)


# ---------------------------------------------------------------------------
# Two-bone (foot/hand IK)
# ---------------------------------------------------------------------------


def test_two_bone_solver_hits_an_exact_target():
    root = (0.0, 8.0, 0.0)
    mid = (0.0, 4.0, 0.0)
    end = (0.0, 0.0, 0.0)
    target = (2.0, 1.0, 1.0)

    result = ik.solve_two_bone(root, mid, end, target, root_name="左足", mid_name="左ひざ")
    assert result.error < 1e-3
    assert set(result.rotations) == {"左足", "左ひざ"}
    assert vec_distance(result.end_effector, target) < 1e-3


def test_two_bone_solver_clamps_an_over_extended_target():
    """Total length 8; asking for 20 must straighten the leg, not break it."""
    result = ik.solve_two_bone((0, 8, 0), (0, 4, 0), (0, 0, 0), (0, -12, 0))
    assert result.reachable is False
    assert result.error > 0.0
    assert result.notes


def test_pole_vector_controls_the_knee_direction():
    front = ik.solve_two_bone((0, 8, 0), (0, 4, 0), (0, 0, 0), (0, 2, 2), pole=(0, 4, 5))
    back = ik.solve_two_bone((0, 8, 0), (0, 4, 0), (0, 0, 0), (0, 2, 2), pole=(0, 4, -5))
    assert front.positions != back.positions


# ---------------------------------------------------------------------------
# Gaze (spec 4.3: 70% eyes / 20% head / 10% neck)
# ---------------------------------------------------------------------------


def test_gaze_uses_the_golden_ratio_distribution():
    rotations = ik.solve_gaze((0.0, 16.0, 0.0), (6.0, 16.0, 10.0))
    assert set(rotations) == {"両目", "頭", "首"}

    eye_yaw = abs(quat_to_euler(rotations["両目"])[1])
    head_yaw = abs(quat_to_euler(rotations["頭"])[1])
    neck_yaw = abs(quat_to_euler(rotations["首"])[1])

    assert eye_yaw > head_yaw > neck_yaw
    # 70 : 20 : 10
    assert head_yaw == pytest.approx(eye_yaw * 20 / 70, rel=0.15)
    assert neck_yaw == pytest.approx(eye_yaw * 10 / 70, rel=0.2)


def test_gaze_straight_ahead_is_no_rotation():
    rotations = ik.solve_gaze((0.0, 16.0, 0.0), (0.0, 16.0, 10.0))
    for quat in rotations.values():
        assert quat == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)


def test_eye_rotation_is_clamped_to_a_human_range():
    """A target behind the head must not spin the eyeballs around."""
    rotations = ik.solve_gaze((0.0, 16.0, 0.0), (0.0, 16.0, -10.0), max_eye_deg=25.0)
    eye_yaw = abs(quat_to_euler(rotations["両目"])[1])
    assert eye_yaw <= 25.0 + 1e-6


def test_custom_gaze_distribution():
    rotations = ik.solve_gaze(
        (0.0, 16.0, 0.0),
        (5.0, 16.0, 10.0),
        distribution={"両目": 0.2, "頭": 0.8, "首": 0.0},
    )
    eye_yaw = abs(quat_to_euler(rotations["両目"])[1])
    head_yaw = abs(quat_to_euler(rotations["頭"])[1])
    assert head_yaw > eye_yaw
    assert quat_to_euler(rotations["首"])[1] == pytest.approx(0.0, abs=1e-6)


def test_gaze_target_direction_is_actually_toward_the_target():
    eye = (0.0, 16.0, 0.0)
    target = (0.0, 16.0 + 5.0, 10.0)     # up and forward
    rotations = ik.solve_gaze(eye, target)
    aimed = quat_rotate_vector(rotations["両目"], (0.0, 0.0, 1.0))
    # Looking up means the aimed vector gains +Y.
    assert aimed[1] > 0.0


# ---------------------------------------------------------------------------
# Foot grounding
# ---------------------------------------------------------------------------


def test_foot_targets_are_lifted_to_ankle_height():
    targets = ik.foot_ik_targets_from_ground(
        {"左足ＩＫ": (0.9, -0.4, 0.0), "右足ＩＫ": (-0.9, 0.3, 0.0)},
        ground_y=0.0,
        ankle_height=1.2,
    )
    for position in targets.values():
        assert position[1] == pytest.approx(1.2, abs=1e-6)


def test_foot_targets_respect_a_raised_floor():
    targets = ik.foot_ik_targets_from_ground({"左足ＩＫ": (0, 0, 0)}, ground_y=5.0)
    assert targets["左足ＩＫ"][1] > 5.0


def test_gaze_is_deterministic():
    a = ik.solve_gaze((0, 16, 0), (3, 15, 8))
    b = ik.solve_gaze((0, 16, 0), (3, 15, 8))
    assert a == b


def test_degenerate_gaze_when_the_target_is_the_eye():
    """Coincident eye and target must not produce NaNs."""
    rotations = ik.solve_gaze((0, 16, 0), (0, 16, 0))
    for quat in rotations.values():
        assert all(not math.isnan(c) for c in quat)
