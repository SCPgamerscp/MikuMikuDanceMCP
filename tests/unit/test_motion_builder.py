"""Motion construction, blending, layering and cleanup."""

from __future__ import annotations

import pytest

from mmd_mcp.core import motion_builder as mb
from mmd_mcp.core.math_3d import quat_angle_between, quat_from_euler, quat_to_euler
from mmd_mcp.parsers.vmd_parser import VmdMotion


# ---------------------------------------------------------------------------
# Frame construction
# ---------------------------------------------------------------------------


def test_make_bone_frame_accepts_euler_degrees():
    frame = mb.make_bone_frame("頭", 10, rotation_euler=(15, 0, 0))
    assert frame.name == "頭"
    assert frame.frame == 10
    assert quat_to_euler(frame.rotation) == pytest.approx((15, 0, 0), abs=1e-4)


def test_make_bone_frame_applies_an_easing_preset():
    linear = mb.make_bone_frame("頭", 0, easing="linear")
    ease = mb.make_bone_frame("頭", 0, easing="ease_in_out")
    assert linear.get_bezier(3) != ease.get_bezier(3)


def test_explicit_bezier_wins_over_the_preset():
    frame = mb.make_bone_frame("頭", 0, easing="linear", bezier=(64, 0, 64, 127))
    assert frame.get_bezier(3) == (64, 0, 64, 127)


def test_bone_name_is_normalized_on_the_way_in():
    assert mb.make_bone_frame("head", 0).name == "頭"


# ---------------------------------------------------------------------------
# Sampling / interpolation
# ---------------------------------------------------------------------------


def test_sample_between_two_keys():
    frames = [
        mb.make_bone_frame("センター", 0, position=(0, 0, 0)),
        mb.make_bone_frame("センター", 10, position=(10, 0, 0), easing="linear"),
    ]
    mid = mb.sample_bone_at(frames, 5)
    assert mid is not None
    assert 0.0 < mid.position[0] < 10.0


def test_sampling_outside_the_range_clamps_to_the_endpoints():
    frames = [
        mb.make_bone_frame("センター", 5, position=(1, 0, 0)),
        mb.make_bone_frame("センター", 10, position=(2, 0, 0)),
    ]
    assert mb.sample_bone_at(frames, 0).position[0] == pytest.approx(1.0)
    assert mb.sample_bone_at(frames, 99).position[0] == pytest.approx(2.0)
    assert mb.sample_bone_at([], 3) is None


def test_smart_mode_uses_slerp_for_rotation():
    """'smart' must not linearly interpolate quaternion components.

    Sampled at t=0.25, not the midpoint: at exactly t=0.5 normalized-lerp and
    slerp coincide (both land on the bisector), so the midpoint cannot tell the
    two modes apart.
    """
    a = mb.make_bone_frame("頭", 0, rotation_euler=(0, 0, 0), easing="linear")
    b = mb.make_bone_frame("頭", 40, rotation_euler=(0, 150, 0), easing="linear")
    smart = mb.interpolate_bone_frames(a, b, 10, mode="smart")
    simple = mb.interpolate_bone_frames(a, b, 10, mode="simple")

    # Slerp holds constant angular velocity: a quarter of the way is 150/4 deg.
    assert quat_angle_between(a.rotation, smart.rotation) == pytest.approx(37.5, abs=1.5)
    assert quat_angle_between(smart.rotation, simple.rotation) > 0.5


# ---------------------------------------------------------------------------
# Combining motions
# ---------------------------------------------------------------------------


def test_blend_motions_is_weighted():
    base = VmdMotion(bone_frames=[mb.make_bone_frame("頭", 0, rotation_euler=(0, 0, 0))])
    overlay = VmdMotion(bone_frames=[mb.make_bone_frame("頭", 0, rotation_euler=(0, 40, 0))])

    quarter = mb.blend_motions(base, overlay, weight=0.25)
    half = mb.blend_motions(base, overlay, weight=0.5)

    q = abs(quat_to_euler(quarter.bone_frames[0].rotation)[1])
    h = abs(quat_to_euler(half.bone_frames[0].rotation)[1])
    assert 0 < q < h < 40


def test_blend_can_be_restricted_to_named_bones():
    base = VmdMotion(bone_frames=[
        mb.make_bone_frame("頭", 0, rotation_euler=(0, 0, 0)),
        mb.make_bone_frame("左腕", 0, rotation_euler=(0, 0, 0)),
    ])
    overlay = VmdMotion(bone_frames=[
        mb.make_bone_frame("頭", 0, rotation_euler=(0, 40, 0)),
        mb.make_bone_frame("左腕", 0, rotation_euler=(0, 40, 0)),
    ])
    blended = mb.blend_motions(base, overlay, weight=1.0, bones=["頭"])
    by_name = {f.name: f for f in blended.bone_frames}
    assert abs(quat_to_euler(by_name["頭"].rotation)[1]) > 30
    assert abs(quat_to_euler(by_name["左腕"].rotation)[1]) < 1


def test_additive_layer_adds_on_top():
    base = VmdMotion(bone_frames=[mb.make_bone_frame("上半身", 0, rotation_euler=(10, 0, 0))])
    layer = VmdMotion(bone_frames=[mb.make_bone_frame("上半身", 0, rotation_euler=(5, 0, 0))])
    result = mb.additive_layer(base, layer)
    assert quat_to_euler(result.bone_frames[0].rotation)[0] == pytest.approx(15.0, abs=0.5)


def test_concatenate_places_clips_in_sequence():
    first = mb.build_nod(0, times=1)
    second = mb.build_wave(0, cycles=1)
    joined = mb.concatenate_motions([first, second], transition_frames=10)

    assert joined.max_frame >= first.max_frame + second.max_frame - 10
    assert set(second.bone_names) <= set(joined.bone_names)


def test_concatenate_a_single_clip_is_a_copy():
    clip = mb.build_nod(0, times=1)
    joined = mb.concatenate_motions([clip])
    assert len(joined.bone_frames) == len(clip.bone_frames)
    assert joined is not clip


def test_concatenate_nothing_returns_an_empty_motion():
    assert mb.concatenate_motions([]).bone_frames == []


def test_gap_frames_insert_a_pause():
    clip = mb.build_nod(0, times=1)
    tight = mb.concatenate_motions([clip, clip], transition_frames=5, gap_frames=0)
    spaced = mb.concatenate_motions([clip, clip], transition_frames=5, gap_frames=30)
    assert spaced.max_frame > tight.max_frame


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


def test_smoothing_reports_what_it_touched_and_reduces_jitter():
    motion = VmdMotion()
    for i, yaw in enumerate([0, 12, -6, 14, 4, 10, 0]):
        motion.bone_frames.append(mb.make_bone_frame("頭", i * 3, rotation_euler=(0, yaw, 0)))

    smoothed, report = mb.smooth_motion(motion, window=3)
    assert "頭" in report.smoothed_bones

    def variation(frames):
        return sum(
            quat_angle_between(frames[i].rotation, frames[i + 1].rotation)
            for i in range(len(frames) - 1)
        )

    assert variation(smoothed.bone_frames) < variation(motion.bone_frames)


def test_gimbal_jumps_are_detected_and_recorded():
    motion = VmdMotion()
    for i, quat in enumerate([
        quat_from_euler(0, 0, 0),
        quat_from_euler(0, 10, 0),
        quat_from_euler(0, 179, 0),   # the artifact
        quat_from_euler(0, 20, 0),
    ]):
        motion.bone_frames.append(mb.make_bone_frame("首", i * 2, rotation=quat))

    _, report = mb.smooth_motion(motion, fix_gimbal_jumps=True, jump_threshold_deg=90.0)
    assert report.fixed_jumps.get("首")


def test_key_reduction_removes_redundant_keys_but_keeps_the_shape():
    motion = VmdMotion()
    # A straight-line move sampled every frame: only the endpoints matter.
    for frame in range(0, 31):
        motion.bone_frames.append(
            mb.make_bone_frame("センター", frame, position=(frame * 0.1, 0, 0), easing="linear")
        )

    reduced, report = mb.reduce_keys(motion, position_tolerance=0.02)
    assert report.keys_after < report.keys_before
    frames = sorted(f.frame for f in reduced.bone_frames)
    assert frames[0] == 0 and frames[-1] == 30


def test_key_reduction_keeps_a_genuine_corner():
    motion = VmdMotion()
    positions = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 5, 0), (2, 10, 0)]
    for frame, pos in enumerate(positions):
        motion.bone_frames.append(
            mb.make_bone_frame("センター", frame * 5, position=pos, easing="linear")
        )
    reduced, _ = mb.reduce_keys(motion, position_tolerance=0.01)
    assert 10 in [f.frame for f in reduced.bone_frames]   # the direction change


def test_resample_produces_a_key_every_step_frames():
    motion = mb.build_nod(0, times=1)
    resampled = mb.resample(motion, step=5)
    frames = sorted({f.frame for f in resampled.bone_frames})
    assert all(f % 5 == 0 for f in frames)


# ---------------------------------------------------------------------------
# Pose library and gestures
# ---------------------------------------------------------------------------


def test_pose_library_is_populated_and_usable():
    assert len(mb.POSE_LIBRARY) >= 20
    for name, pose in mb.POSE_LIBRARY.items():
        frames = mb.pose_to_frames(pose, 0)
        # "rest" is deliberately empty -- it *is* the absence of any offset.
        if name == "rest":
            assert frames == []
        else:
            assert frames, f"pose {name} produced no frames"


def test_pose_names_tolerate_spacing_and_case():
    assert mb.resolve_pose("t_pose") is mb.POSE_LIBRARY["t_pose"]
    assert mb.resolve_pose("tpose") is mb.POSE_LIBRARY["t_pose"]
    assert mb.resolve_pose("T Pose") is mb.POSE_LIBRARY["t_pose"]


def test_procedural_motion_from_pose_steps():
    motion = mb.build_procedural_motion(
        [
            mb.MotionStep(pose="rest", frame=0),
            mb.MotionStep(pose="wave_up", frame=20, hold_frames=10),
        ],
        model_name="ミク",
    )
    assert motion.model_name == "ミク"
    assert motion.max_frame >= 30
    assert motion.bone_frames


def test_unknown_pose_names_raise_with_suggestions():
    """The caller is usually an LLM: list the options so it can retry."""
    with pytest.raises(KeyError) as excinfo:
        mb.build_procedural_motion([mb.MotionStep(pose="breakdance", frame=0)])
    message = str(excinfo.value)
    assert "breakdance" in message
    assert "t_pose" in message


@pytest.mark.parametrize("gesture", sorted(mb.GESTURE_BUILDERS))
def test_every_registered_gesture_builds(gesture):
    motion = mb.build_gesture(gesture)
    assert motion.bone_frames
    assert motion.max_frame > 0


def test_gesture_intensity_parameters_change_the_result():
    shallow = mb.build_bow(depth="shallow")
    deep = mb.build_bow(depth="deep")
    shallow_pitch = max(abs(quat_to_euler(f.rotation)[0]) for f in shallow.bone_frames)
    deep_pitch = max(abs(quat_to_euler(f.rotation)[0]) for f in deep.bone_frames)
    assert deep_pitch > shallow_pitch


def test_breathing_is_periodic_and_subtle():
    motion = mb.build_breathing(180, period_frames=90)
    assert motion.bone_frames
    # Breathing must never read as a bow: keep it under a few degrees.
    assert max(abs(quat_to_euler(f.rotation)[0]) for f in motion.bone_frames) < 6.0


def test_idle_sway_is_reproducible_with_a_seed():
    a = mb.build_idle_sway(120, seed=7)
    b = mb.build_idle_sway(120, seed=7)
    c = mb.build_idle_sway(120, seed=8)
    assert [f.rotation for f in a.bone_frames] == [f.rotation for f in b.bone_frames]
    assert [f.rotation for f in a.bone_frames] != [f.rotation for f in c.bone_frames]


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def test_bone_filter_keeps_or_drops_a_group():
    motion = VmdMotion(bone_frames=[
        mb.make_bone_frame("頭", 0),
        mb.make_bone_frame("左足", 0),
    ])
    kept = mb.apply_bone_filter(motion, "lower_body", keep=True)
    dropped = mb.apply_bone_filter(motion, "lower_body", keep=False)

    assert "左足" in kept.bone_names and "頭" not in kept.bone_names
    assert "頭" in dropped.bone_names and "左足" not in dropped.bone_names


def test_iter_bone_tracks_groups_and_sorts():
    motion = VmdMotion(bone_frames=[
        mb.make_bone_frame("頭", 20),
        mb.make_bone_frame("頭", 0),
        mb.make_bone_frame("左腕", 10),
    ])
    tracks = dict(mb.iter_bone_tracks(motion))
    assert [f.frame for f in tracks["頭"]] == [0, 20]
    assert len(tracks["左腕"]) == 1
