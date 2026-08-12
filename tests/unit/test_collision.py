"""Tests for :mod:`mmd_mcp.core.collision`.

The point of this module is *not* to be a physics engine -- MMD's own Bullet
solver stays in charge.  It is to catch the handful of artifacts that make an
otherwise good motion look broken (arms inside the torso, feet through the
floor, knees locked backwards) and to describe a fix the user can approve.

So the tests care about two things above all:

1. A clean pose must report **nothing**.  A detector that cries wolf on good
   input is worse than no detector, because the user learns to ignore it.
2. Nothing here may ever mutate the motion.  Corrections are *proposals*.
"""

from __future__ import annotations

import math

import pytest

from mmd_mcp.core import collision
from mmd_mcp.core.collision import Capsule

# ---------------------------------------------------------------------------
# Poses
# ---------------------------------------------------------------------------

#: A relaxed standing pose: arms clear of the body, feet on the floor, joints
#: slightly bent.  Everything below is a deliberate perturbation of this.
STANDING: dict[str, tuple[float, float, float]] = {
    "センター": (0.0, 8.0, 0.0),
    "下半身": (0.0, 8.0, 0.0),
    "上半身": (0.0, 12.0, 0.0),
    "首": (0.0, 16.0, 0.0),
    "頭": (0.0, 17.0, 0.0),
    "左腕": (1.6, 15.2, 0.0),
    "左ひじ": (3.3, 13.0, 0.0),
    "左手首": (4.6, 11.0, 0.0),
    "右腕": (-1.6, 15.2, 0.0),
    "右ひじ": (-3.3, 13.0, 0.0),
    "右手首": (-4.6, 11.0, 0.0),
    "左足": (0.9, 8.0, 0.0),
    "左ひざ": (1.0, 4.2, 0.2),
    "左足首": (0.9, 1.2, 0.0),
    "左つま先": (0.9, 0.15, -1.2),
    "右足": (-0.9, 8.0, 0.0),
    "右ひざ": (-1.0, 4.2, 0.2),
    "右足首": (-0.9, 1.2, 0.0),
    "右つま先": (-0.9, 0.15, -1.2),
}


def pose(**overrides) -> dict[str, tuple[float, float, float]]:
    """STANDING with individual bones moved."""
    out = dict(STANDING)
    out.update(overrides)
    return out


# ---------------------------------------------------------------------------
# Capsule geometry
# ---------------------------------------------------------------------------


def test_capsule_distance_is_surface_to_surface():
    """Two parallel capsules 2.0 apart with radius 0.5 leave a 1.0 gap."""
    a = Capsule("a", (0.0, 0.0, 0.0), (0.0, 4.0, 0.0), 0.5)
    b = Capsule("b", (2.0, 0.0, 0.0), (2.0, 4.0, 0.0), 0.5)
    assert collision.capsule_distance(a, b) == pytest.approx(1.0)


def test_capsule_distance_is_negative_when_overlapping():
    """Overlap must be reported as a negative distance, not clamped to zero.

    The depth drives the size of the proposed correction, so the sign and
    magnitude both matter.
    """
    a = Capsule("a", (0.0, 0.0, 0.0), (0.0, 4.0, 0.0), 0.5)
    b = Capsule("b", (0.6, 0.0, 0.0), (0.6, 4.0, 0.0), 0.5)
    assert collision.capsule_distance(a, b) == pytest.approx(-0.4)


def test_capsule_distance_uses_the_nearest_point_on_crossing_segments():
    """Perpendicular, offset-in-Z capsules -- the closest points are interior."""
    a = Capsule("a", (-2.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.25)
    b = Capsule("b", (0.0, -2.0, 1.0), (0.0, 2.0, 1.0), 0.25)
    assert collision.capsule_distance(a, b) == pytest.approx(0.5)


def test_capsule_distance_handles_a_degenerate_zero_length_segment():
    """A limb whose two bones coincide must not divide by zero."""
    a = Capsule("a", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.5)
    b = Capsule("b", (3.0, 0.0, 0.0), (3.0, 4.0, 0.0), 0.5)
    d = collision.capsule_distance(a, b)
    assert math.isfinite(d)
    assert d == pytest.approx(2.0)


def test_closest_point_on_a_capsule_clamps_to_the_segment_ends():
    cap = Capsule("a", (0.0, 0.0, 0.0), (0.0, 4.0, 0.0), 0.5)
    assert cap.closest_point_to((0.0, -10.0, 0.0)) == pytest.approx((0.0, 0.0, 0.0))
    assert cap.closest_point_to((0.0, 99.0, 0.0)) == pytest.approx((0.0, 4.0, 0.0))
    assert cap.closest_point_to((5.0, 2.0, 0.0)) == pytest.approx((0.0, 2.0, 0.0))


def test_bounding_box_of_a_pose():
    box = collision.bounding_box(STANDING.values())
    assert box.min[1] == pytest.approx(0.15)
    assert box.max[1] == pytest.approx(17.0)
    assert box.contains((0.0, 8.0, 0.0))
    assert not box.contains((0.0, 40.0, 0.0))
    assert box.expand(30.0).contains((0.0, 40.0, 0.0))


def test_bounding_box_of_nothing_is_a_point_not_a_crash():
    box = collision.bounding_box([])
    assert box.min == (0.0, 0.0, 0.0) and box.size == (0.0, 0.0, 0.0)


def test_bounding_boxes_intersect_symmetrically():
    a = collision.bounding_box([(0.0, 0.0, 0.0), (2.0, 2.0, 2.0)])
    b = collision.bounding_box([(1.0, 1.0, 1.0), (3.0, 3.0, 3.0)])
    c = collision.bounding_box([(9.0, 9.0, 9.0), (10.0, 10.0, 10.0)])
    assert a.intersects(b) and b.intersects(a)
    assert not a.intersects(c) and not c.intersects(a)


# ---------------------------------------------------------------------------
# Body model
# ---------------------------------------------------------------------------


def test_build_body_capsules_covers_every_segment_of_a_full_rig():
    caps = collision.build_body_capsules(STANDING)
    assert {c.name for c in caps} == {label for label, _, _, _ in collision.BODY_SEGMENTS}


def test_build_body_capsules_skips_segments_with_missing_bones():
    """A model without arms (a prop, a stage) must degrade, not raise."""
    caps = collision.build_body_capsules({"下半身": (0, 8, 0), "首": (0, 16, 0)})
    assert [c.name for c in caps] == ["torso"]


# ---------------------------------------------------------------------------
# Self-penetration
# ---------------------------------------------------------------------------


def test_a_relaxed_standing_pose_is_reported_clean():
    """The single most important test in the file: no false positives."""
    assert collision.detect_self_penetration(STANDING) == []


def test_forearm_driven_into_the_opposite_thigh_is_detected():
    issues = collision.detect_self_penetration(
        pose(左ひじ=(-0.4, 9.0, 0.0), 左手首=(-0.9, 5.5, 0.0))
    )
    assert issues, "an arm buried in the far thigh must be reported"
    kinds = {i.kind for i in issues}
    assert kinds == {"penetration"}
    assert all(i.depth > 0 for i in issues)


def test_adjacent_segments_that_always_touch_are_ignored():
    """Upper arm and forearm share a joint; reporting that pair is noise.

    A fully folded elbow puts the two capsules deeply "inside" each other, and a
    naive checker would flag every bent arm in every motion ever made.
    """
    folded = pose(左手首=(1.7, 15.0, 0.0))  # hand back up beside the shoulder
    reported = {
        frozenset(i.parts) for i in collision.detect_self_penetration(folded)
    }
    assert frozenset({"upper_arm_l", "lower_arm_l"}) not in reported


def test_penetration_severity_escalates_with_depth():
    shallow = collision.detect_self_penetration(
        pose(左ひじ=(0.55, 9.4, 0.0), 左手首=(0.6, 6.0, 0.0))
    )
    deep = collision.detect_self_penetration(
        pose(左ひじ=(-0.9, 8.0, 0.0), 左手首=(-0.9, 4.4, 0.0))
    )
    assert deep, "the deep case must at least be detected"
    assert any(i.severity == "error" for i in deep)
    if shallow:
        assert max(i.depth for i in deep) > max(i.depth for i in shallow)


def test_tolerance_can_be_loosened_to_silence_grazing_contact():
    grazing = pose(左ひじ=(0.6, 9.5, 0.0), 左手首=(0.7, 6.0, 0.0))
    strict = collision.detect_self_penetration(grazing, tolerance=0.5)
    loose = collision.detect_self_penetration(grazing, tolerance=-5.0)
    assert len(strict) >= len(loose)
    assert loose == []


# ---------------------------------------------------------------------------
# Floor
# ---------------------------------------------------------------------------


def test_feet_resting_on_the_floor_are_clean():
    assert collision.detect_floor_penetration(STANDING) == []


def test_a_foot_below_the_floor_is_detected_with_its_depth():
    issues = collision.detect_floor_penetration(pose(左足首=(0.9, -0.5, 0.0)))
    assert [i.parts for i in issues] == [("左足首",)]
    assert issues[0].depth == pytest.approx(0.5)
    assert issues[0].severity == "error"


def test_a_barely_sunk_foot_is_a_warning_not_an_error():
    """Sub-millimetre sinking is a rounding artifact, not a broken motion."""
    issues = collision.detect_floor_penetration(pose(左足首=(0.9, -0.1, 0.0)))
    assert [i.severity for i in issues] == ["warning"]


def test_ground_plane_can_be_raised_for_a_stage():
    """Dancing on a 5-unit-high stage: the floor is at y=5, not y=0."""
    on_stage = pose(**{k: (v[0], v[1] + 5.0, v[2]) for k, v in STANDING.items()})
    assert collision.detect_floor_penetration(on_stage, ground_y=5.0) == []
    sunk = collision.detect_floor_penetration(STANDING, ground_y=5.0)
    assert {i.parts[0] for i in sunk} >= {"左足首", "右足首", "左つま先", "右つま先"}


# ---------------------------------------------------------------------------
# Hyperextension
# ---------------------------------------------------------------------------


def test_a_slightly_bent_knee_is_accepted():
    assert collision.detect_hyperextension(STANDING) == []


def test_a_perfectly_straight_knee_is_flagged():
    """180deg is anatomically impossible to hold and reads as a snapped leg."""
    straight = pose(左ひざ=(0.9, 4.2, 0.0), 左足首=(0.9, 0.4, 0.0))
    issues = collision.detect_hyperextension(straight)
    assert [i.parts for i in issues] == [("left knee",)]
    assert issues[0].kind == "hyperextension"
    assert issues[0].severity == "warning"


def test_the_straightness_threshold_is_configurable():
    """A stylised rig may want stricter (or looser) knees than the 178deg default."""
    assert collision.detect_hyperextension(STANDING) == []
    strict = collision.detect_hyperextension(STANDING, max_angle_deg=150.0)
    # The relaxed pose keeps every limb well over 150deg, so all four joints trip.
    assert {i.parts[0] for i in strict} == {
        "left knee", "right knee", "left elbow", "right elbow"
    }


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def test_analyze_frame_runs_all_three_detectors():
    broken = pose(
        左足首=(0.9, -0.6, 0.0),
        左ひざ=(0.9, 4.2, 0.0),
        右ひじ=(0.2, 9.0, 0.0),
        右手首=(0.6, 5.6, 0.0),
    )
    kinds = {i.kind for i in collision.analyze_frame(broken, frame=7)}
    assert kinds == {"floor", "hyperextension", "penetration"}
    assert all(i.frame == 7 for i in collision.analyze_frame(broken, frame=7))


def test_a_clean_plan_says_so_in_plain_language():
    plan = collision.build_correction_plan({0: STANDING, 30: STANDING})
    assert plan.is_clean
    assert plan.frames_checked == 2
    assert plan.corrections == []
    assert "No interpenetration" in plan.human_summary()


def test_a_floor_issue_proposes_lifting_the_foot_ik_bone():
    """The fix has to target the bone an animator would actually key.

    Translating 左足首 does nothing useful in MMD -- the leg is driven by 左足ＩＫ.
    """
    plan = collision.build_correction_plan({12: pose(左足首=(0.9, -0.4, 0.0))})
    assert len(plan.corrections) == 1
    fix = plan.corrections[0]
    assert fix.bone == "左足ＩＫ"
    assert fix.kind == "translate"
    assert fix.frame == 12
    # Lift clears the floor with a small margin rather than landing exactly on it.
    assert fix.delta_position[1] > 0.4
    assert fix.reason


def test_a_hyperextension_issue_proposes_a_small_inward_bend():
    plan = collision.build_correction_plan(
        {0: pose(左ひざ=(0.9, 4.2, 0.0), 左足首=(0.9, 0.4, 0.0))}
    )
    fix = next(c for c in plan.corrections if c.bone == "左ひざ")
    assert fix.kind == "rotate"
    assert -8.0 <= fix.delta_euler[0] < 0.0, "bend forward, and only slightly"


def test_a_penetrating_arm_proposes_an_outward_shoulder_rotation():
    plan = collision.build_correction_plan(
        {0: pose(左ひじ=(-0.4, 9.0, 0.0), 左手首=(-0.9, 5.5, 0.0))}
    )
    rotations = [c for c in plan.corrections if c.kind == "rotate"]
    assert rotations, "an arm inside the body should get a rotation proposal"
    assert all(c.bone in {"左腕", "右腕"} for c in rotations)
    # Left arm swings +Z, right arm -Z: away from the midline in both cases.
    for c in rotations:
        sign = 1.0 if c.bone.startswith("左") else -1.0
        assert c.delta_euler[2] * sign > 0
        assert abs(c.delta_euler[2]) <= 20.0, "corrections must stay subtle"


def test_the_plan_is_a_proposal_and_says_so_in_its_payload():
    """Spec 4.4: auto-fixes must never be applied without user confirmation."""
    plan = collision.build_correction_plan({0: pose(左足首=(0.9, -0.4, 0.0))})
    payload = plan.to_dict()
    assert payload["applied"] is False
    assert "approval" in payload["note"].lower()
    assert payload["issue_count"] == len(plan.issues)
    assert payload["is_clean"] is False
    assert payload["summary"] == plan.human_summary()
    assert "NOT applied" in payload["summary"]


def test_the_plan_never_mutates_the_input_pose():
    original = pose(左足首=(0.9, -0.4, 0.0))
    snapshot = {k: tuple(v) for k, v in original.items()}
    collision.build_correction_plan({0: original})
    assert {k: tuple(v) for k, v in original.items()} == snapshot


def test_plan_payload_is_truncated_so_a_broken_motion_cannot_flood_the_llm():
    """1000 bad frames must not produce a 1000-entry tool response."""
    frames = {f: pose(左足首=(0.9, -0.4, 0.0)) for f in range(300)}
    plan = collision.build_correction_plan(frames)
    payload = plan.to_dict()
    assert payload["issue_count"] == 300      # the count stays honest ...
    assert len(payload["issues"]) == 200      # ... only the listing is capped
    assert len(payload["corrections"]) == 200


def test_error_count_only_counts_errors():
    plan = collision.build_correction_plan(
        {0: pose(左足首=(0.9, -0.5, 0.0)), 1: pose(右足首=(-0.9, -0.1, 0.0))}
    )
    assert plan.error_count == 1
    assert len(plan.issues) == 2
