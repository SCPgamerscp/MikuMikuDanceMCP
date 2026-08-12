"""Tests for :mod:`mmd_mcp.core.camera`.

Camera work is the difference between "a model moving" and "a video".  These
tests pin the conventions that are easy to get silently wrong -- MMD stores the
camera distance as a *negative* number and its rotation in *radians*, while the
whole API surface above talks in positive distances and degrees.  Get that
backwards and the camera ends up inside the model, facing away.
"""

from __future__ import annotations

import math

import pytest

from mmd_mcp.core import camera
from mmd_mcp.core import math_3d as m3
from mmd_mcp.core.camera import Shot

# ---------------------------------------------------------------------------
# Shot -> CameraFrame conversion
# ---------------------------------------------------------------------------


def test_distance_is_written_to_the_vmd_as_negative():
    """MMD's camera distance field is negative; a positive value flips the view.

    The API takes a friendly positive distance, so the sign conversion lives in
    exactly one place and must stay there.
    """
    frame = Shot(0, 30, distance=35.0).to_camera_frame(0)
    assert frame.distance == pytest.approx(-35.0)


def test_a_distance_given_as_negative_is_not_double_negated():
    """Defensive: a caller who already knows the convention must not break it."""
    assert Shot(0, 30, distance=-35.0).to_camera_frame(0).distance == pytest.approx(-35.0)


def test_angles_are_degrees_at_the_api_and_radians_in_the_file():
    frame = Shot(0, 10, angles=(30.0, -90.0, 12.0)).to_camera_frame(0)
    pitch, yaw, roll = frame.rotation
    assert pitch == pytest.approx(math.radians(30.0))
    assert yaw == pytest.approx(math.radians(-90.0))
    assert roll == pytest.approx(math.radians(12.0))


def test_look_at_becomes_the_camera_centre_position():
    frame = Shot(0, 10, look_at=(1.0, 12.0, -3.0)).to_camera_frame(7)
    assert frame.position == pytest.approx((1.0, 12.0, -3.0))
    assert frame.frame == 7
    assert frame.perspective is True


def test_camera_interpolation_fills_all_six_channels():
    """The camera curve is 6 channels x 4 bytes; a short tuple corrupts the VMD."""
    frame = Shot(0, 10, easing="ease_in_out").to_camera_frame(0)
    assert len(frame.interpolation) == 24


def test_linear_easing_produces_a_true_straight_line():
    """MMD's (20,20,107,107) looks like an ease but both handles sit on the
    diagonal, so the response really is y = x.  Assert the *behaviour* rather
    than the byte values, which have several equivalent linear spellings.
    """
    x1, y1, x2, y2 = m3.easing_preset("linear")
    assert (x1, y1) == (y1, x1) and (x2, y2) == (y2, x2)
    for t in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert m3.apply_easing("linear", t) == pytest.approx(t, abs=1e-3)

    # ... and the camera writer must carry that curve through unchanged.
    frame = Shot(0, 10, easing="linear").to_camera_frame(0)
    assert list(frame.interpolation[:4]) == [x1, x2, y1, y2]


def test_an_unknown_easing_falls_back_instead_of_raising():
    """A typo in an easing name must not lose the whole camera sequence."""
    frame = Shot(0, 10, easing="wobbly-jazz-hands").to_camera_frame(0)
    assert len(frame.interpolation) == 24


# ---------------------------------------------------------------------------
# Shot presets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", sorted(camera.SHOT_PRESETS))
def test_every_shot_preset_builds_a_usable_shot(preset):
    shot = camera.make_shot(preset, 0, 60)
    assert shot.distance > 0
    assert 10 <= shot.fov <= 60, "an unusable FOV would distort every frame"
    assert shot.label.startswith(preset)
    assert shot.end_frame > shot.start_frame


def test_presets_are_ordered_from_wide_to_tight():
    """The framing vocabulary only means something if the distances agree with it."""
    d = {k: camera.SHOT_PRESETS[k][0] for k in camera.SHOT_PRESETS}
    assert d["wide"] > d["full_body"] > d["medium"] > d["bust"] > d["close_up"] > d["extreme_close"]


def test_tighter_shots_look_higher_up_the_body():
    """A close-up aimed at the hips is a famous beginner mistake."""
    h = camera.FRAMING_HEIGHT
    assert h["full_body"] < h["medium"] < h["bust"] < h["close_up"] <= h["extreme_close"]


def test_low_and_high_angle_tilt_in_opposite_directions():
    assert camera.SHOT_PRESETS["low_angle"][1][0] < 0 < camera.SHOT_PRESETS["high_angle"][1][0]


def test_left_and_right_profiles_are_mirror_yaws():
    left = camera.SHOT_PRESETS["profile_left"][1][1]
    right = camera.SHOT_PRESETS["profile_right"][1][1]
    assert left == pytest.approx(-right)


def test_dutch_angle_is_the_only_preset_with_roll():
    rolled = {k for k, (_, a, _, _) in camera.SHOT_PRESETS.items() if abs(a[2]) > 1e-6}
    assert rolled == {"dutch"}


def test_make_shot_honours_an_explicit_look_at():
    shot = camera.make_shot("close_up", 0, 30, look_at=(5.0, 20.0, 1.0))
    assert shot.look_at == (5.0, 20.0, 1.0)


def test_unknown_preset_lists_the_valid_ones():
    """The caller is usually an LLM; a bare KeyError gives it nothing to retry with."""
    with pytest.raises(KeyError) as excinfo:
        camera.make_shot("bullet_time", 0, 30)
    assert "close_up" in str(excinfo.value)


def test_preset_lookup_ignores_case_and_padding():
    assert camera.make_shot("  Close_Up ", 0, 30).distance == camera.SHOT_PRESETS["close_up"][0]


# ---------------------------------------------------------------------------
# Sequences
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("style", sorted(camera.SEQUENCE_STYLES))
def test_every_style_produces_a_sequence_that_covers_the_timeline(style):
    motion = camera.build_camera_sequence(600, style=style, seed=1)
    assert motion.camera_frames
    assert motion.camera_frames[0].frame == 0
    assert motion.camera_frames[-1].frame >= 500, "the last shot must reach the end"


def test_camera_frames_come_out_sorted():
    """MMD reads keys in file order; unsorted keys make the camera jump."""
    frames = [c.frame for c in camera.build_camera_sequence(400, seed=3).camera_frames]
    assert frames == sorted(frames)


def test_the_camera_motion_is_named_for_the_camera_slot():
    motion = camera.build_camera_sequence(200)
    assert motion.model_name == "カメラ・照明"
    assert not motion.bone_frames, "a camera VMD must not carry bone keys"


def test_a_faster_cut_length_yields_more_shots():
    slow = camera.build_camera_sequence(900, style="pv", cut_frames=150, seed=0)
    fast = camera.build_camera_sequence(900, style="pv", cut_frames=30, seed=0)
    assert len(fast.camera_frames) > len(slow.camera_frames)


def test_explicit_cut_points_place_the_cuts_on_the_beat():
    """Spec 4.3: cutting on musical downbeats is what makes the edit feel authored."""
    beats = [0, 64, 128, 192]
    motion = camera.build_camera_sequence(
        256, style="live", cut_points=beats, orbit=False, seed=0
    )
    assert [c.frame for c in motion.camera_frames] == beats


def test_cut_points_that_omit_zero_still_start_at_zero():
    """Otherwise the first N frames have no camera key at all and MMD holds a default."""
    motion = camera.build_camera_sequence(
        300, style="pv", cut_points=[90, 180], orbit=False, seed=0
    )
    assert motion.camera_frames[0].frame == 0


def test_cut_points_beyond_the_end_are_discarded():
    motion = camera.build_camera_sequence(
        120, style="pv", cut_points=[0, 60, 9999], orbit=False, seed=0
    )
    assert max(c.frame for c in motion.camera_frames) <= 120


def test_orbit_adds_a_second_key_per_shot_so_the_frame_is_never_static():
    still = camera.build_camera_sequence(360, cut_frames=90, orbit=False, seed=5)
    moving = camera.build_camera_sequence(360, cut_frames=90, orbit=True, seed=5)
    assert len(moving.camera_frames) > len(still.camera_frames)


def test_orbit_drift_is_reproducible_for_a_given_seed():
    """Reproducibility matters: the user will ask for 'the same but slower'."""
    a = camera.build_camera_sequence(360, seed=42)
    b = camera.build_camera_sequence(360, seed=42)
    c = camera.build_camera_sequence(360, seed=43)
    assert [f.rotation for f in a.camera_frames] == [f.rotation for f in b.camera_frames]
    assert [f.rotation for f in a.camera_frames] != [f.rotation for f in c.camera_frames]


def test_the_look_at_origin_offsets_the_whole_sequence():
    """Framing a model standing at x=20 must not point the camera at the origin."""
    centred = camera.build_camera_sequence(200, orbit=False, seed=0)
    offset = camera.build_camera_sequence(200, look_at=(20.0, 0.0, -5.0), orbit=False, seed=0)
    for a, b in zip(centred.camera_frames, offset.camera_frames):
        assert b.position[0] - a.position[0] == pytest.approx(20.0)
        assert b.position[2] - a.position[2] == pytest.approx(-5.0)
        assert b.position[1] == pytest.approx(a.position[1]), "framing height is preserved"


def test_unknown_style_lists_the_valid_ones():
    with pytest.raises(KeyError) as excinfo:
        camera.build_camera_sequence(100, style="found_footage")
    assert "dialogue" in str(excinfo.value)


def test_dialogue_cuts_slower_than_dramatic():
    """Editing rhythm is the whole point of a style name."""
    assert camera.SEQUENCE_STYLES["dialogue"][1] > camera.SEQUENCE_STYLES["dramatic"][1]


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------


def test_tracking_follows_the_subject_horizontally():
    positions = {f: (f * 0.1, 0.0, 0.0) for f in range(0, 60, 10)}
    motion = camera.build_tracking_camera(positions, preset="medium")
    xs = [c.position[0] for c in motion.camera_frames]
    assert xs == sorted(xs), "the camera must pan the same way the subject walks"
    assert xs[-1] > xs[0]


def test_tracking_raises_the_look_at_to_the_framing_height():
    """Tracking the センター bone at y=0 and aiming there films the floor."""
    motion = camera.build_tracking_camera({0: (0.0, 0.0, 0.0)}, preset="bust")
    assert motion.camera_frames[0].position[1] == pytest.approx(camera.FRAMING_HEIGHT["bust"])


def test_tracking_smooths_out_a_single_frame_jitter():
    """One bad mocap frame should not throw the camera across the stage."""
    positions = {0: (0.0, 0, 0), 10: (0.0, 0, 0), 20: (8.0, 0, 0),
                 30: (0.0, 0, 0), 40: (0.0, 0, 0)}
    motion = camera.build_tracking_camera(positions, smooth_window=3)
    spike = next(c for c in motion.camera_frames if c.frame == 20)
    assert spike.position[0] < 8.0, "the spike must be attenuated"


def test_tracking_can_be_told_not_to_smooth():
    positions = {0: (0.0, 0, 0), 10: (8.0, 0, 0), 20: (0.0, 0, 0)}
    motion = camera.build_tracking_camera(positions, smooth_window=1)
    assert next(c for c in motion.camera_frames if c.frame == 10).position[0] == pytest.approx(8.0)


def test_tracking_can_lead_the_action():
    """A real operator anticipates; leading pulls future positions earlier."""
    positions = {f: (float(f), 0.0, 0.0) for f in range(0, 50, 10)}
    chasing = camera.build_tracking_camera(positions, smooth_window=1, lead_frames=0)
    leading = camera.build_tracking_camera(positions, smooth_window=1, lead_frames=2)
    assert leading.camera_frames[0].position[0] > chasing.camera_frames[0].position[0]


def test_tracking_nothing_returns_an_empty_camera_motion_not_an_error():
    motion = camera.build_tracking_camera({})
    assert motion.camera_frames == []
    assert motion.model_name == "カメラ・照明"


def test_tracking_emits_exactly_one_key_per_sampled_frame():
    positions = {f: (0.0, 0.0, 0.0) for f in (0, 15, 30)}
    assert [c.frame for c in camera.build_tracking_camera(positions).camera_frames] == [0, 15, 30]


# ---------------------------------------------------------------------------
# Dolly / orbit
# ---------------------------------------------------------------------------


def test_a_dolly_in_moves_monotonically_closer():
    motion = camera.build_dolly(0, 90, from_preset="wide", to_preset="close_up")
    # Stored distances are negative, so "closer" means the value increases.
    distances = [abs(c.distance) for c in motion.camera_frames]
    assert distances == sorted(distances, reverse=True)
    assert distances[0] == pytest.approx(camera.SHOT_PRESETS["wide"][0])
    assert distances[-1] == pytest.approx(camera.SHOT_PRESETS["close_up"][0])


def test_a_dolly_out_is_the_reverse():
    motion = camera.build_dolly(0, 90, from_preset="close_up", to_preset="wide")
    distances = [abs(c.distance) for c in motion.camera_frames]
    assert distances == sorted(distances)


def test_a_dolly_spans_exactly_the_requested_frame_range():
    motion = camera.build_dolly(120, 240, steps=6)
    assert motion.camera_frames[0].frame == 120
    assert motion.camera_frames[-1].frame == 240
    assert len(motion.camera_frames) == 7


def test_a_dolly_also_interpolates_the_look_at_height():
    """Pushing from full body to close-up has to tilt up to the face on the way."""
    motion = camera.build_dolly(0, 60, from_preset="full_body", to_preset="close_up")
    heights = [c.position[1] for c in motion.camera_frames]
    assert heights[-1] > heights[0]


def test_a_full_orbit_sweeps_360_degrees():
    motion = camera.build_orbit(0, 120, revolutions=1.0, steps=12)
    yaws = [math.degrees(c.rotation[1]) for c in motion.camera_frames]
    assert yaws[0] == pytest.approx(0.0)
    assert yaws[-1] == pytest.approx(360.0)
    assert yaws == sorted(yaws), "an orbit must not reverse mid-turn"


def test_a_half_orbit_stops_halfway():
    motion = camera.build_orbit(0, 60, revolutions=0.5, steps=6)
    assert math.degrees(motion.camera_frames[-1].rotation[1]) == pytest.approx(180.0)


def test_an_orbit_holds_its_distance_and_target():
    motion = camera.build_orbit(0, 60, look_at=(2.0, 11.0, 0.0), distance=30.0, steps=8)
    assert {round(abs(c.distance), 4) for c in motion.camera_frames} == {30.0}
    assert {c.position for c in motion.camera_frames} == {(2.0, 11.0, 0.0)}


def test_an_orbit_uses_linear_easing_so_the_speed_stays_constant():
    """Eased keys between orbit samples would make the turn lurch."""
    motion = camera.build_orbit(0, 60, steps=4)
    x1, y1, x2, y2 = m3.easing_preset("linear")
    assert list(motion.camera_frames[0].interpolation[:4]) == [x1, x2, y1, y2]


# ---------------------------------------------------------------------------
# Shot lists and documentation
# ---------------------------------------------------------------------------


def test_shots_to_motion_keys_both_ends_of_each_held_shot():
    shots = [camera.make_shot("wide", 0, 60), camera.make_shot("close_up", 60, 120)]
    motion = camera.shots_to_motion(shots)
    assert [c.frame for c in motion.camera_frames] == [0, 60, 60, 120]


def test_a_zero_length_shot_emits_a_single_key():
    motion = camera.shots_to_motion([camera.make_shot("bust", 45, 45)])
    assert [c.frame for c in motion.camera_frames] == [45]


def test_describe_presets_is_self_documenting_for_the_llm():
    """`get_mmd_guidelines`-style self-help: the LLM must be able to read the menu."""
    doc = camera.describe_presets()
    assert set(doc["shots"]) == set(camera.SHOT_PRESETS)
    assert set(doc["styles"]) == set(camera.SEQUENCE_STYLES)
    assert doc["shots"]["close_up"]["description"]
    assert doc["styles"]["pv"]["default_cut_frames"] == camera.SEQUENCE_STYLES["pv"][1]
    # Must be JSON-serialisable: it goes straight out over the MCP wire.
    import json

    json.dumps(doc)
