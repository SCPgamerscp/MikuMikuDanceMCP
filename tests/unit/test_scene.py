"""Tests for :mod:`mmd_mcp.core.scene` -- multi-character staging.

Two invariants dominate this module and both are load-bearing:

* **World placement is keyed on the root bone only.**  Baking a stage offset
  into every bone fights the physics solver and destroys foot IK, and it is an
  easy mistake to make when "just add x to the positions" looks equivalent.
* **外部親 (external parent) is a plan, never a write.**  That state lives in the
  .pmm, which we refuse to rewrite structurally, so the deliverable is a
  human-auditable checklist.
"""

from __future__ import annotations

import json
import math

import pytest

from mmd_mcp.core import scene
from mmd_mcp.core.motion_builder import make_bone_frame
from mmd_mcp.core.scene import Character, ExternalParentLink, HandoffSpec, Placement
from mmd_mcp.parsers.vmd_parser import MorphFrame, VmdMotion


def cast_of(*names: str, style: str = "line", spacing: float = 8.0) -> list[Character]:
    return scene.place_characters(list(names), style=style, spacing=spacing)


def walk_motion() -> VmdMotion:
    """A tiny motion with a root track, a centre track and a morph."""
    motion = VmdMotion(model_name="source")
    motion.bone_frames.extend(
        [
            make_bone_frame("全ての親", 0),
            make_bone_frame("全ての親", 30, position=(0.0, 0.0, 5.0)),
            make_bone_frame("センター", 0, position=(0.0, 1.0, 0.0)),
            make_bone_frame("左足ＩＫ", 15, position=(1.0, 0.0, 2.0)),
        ]
    )
    motion.morph_frames.append(MorphFrame(name="あ", frame=10, weight=1.0))
    return motion


# ---------------------------------------------------------------------------
# Placement primitives
# ---------------------------------------------------------------------------


def test_a_yaw_of_zero_faces_the_default_camera():
    """MMD is left-handed Y-up with the camera down +Z; 0deg must face +Z."""
    assert Placement().facing_vector() == pytest.approx((0.0, 0.0, 1.0))


def test_a_yaw_of_180_faces_away():
    assert Placement(rotation_y_deg=180.0).facing_vector() == pytest.approx(
        (0.0, 0.0, -1.0), abs=1e-9
    )


def test_a_yaw_of_90_faces_positive_x():
    assert Placement(rotation_y_deg=90.0).facing_vector() == pytest.approx((1.0, 0.0, 0.0))


def test_facing_vectors_are_unit_length_at_every_angle():
    for yaw in range(0, 360, 15):
        v = Placement(rotation_y_deg=float(yaw)).facing_vector()
        assert math.sqrt(sum(c * c for c in v)) == pytest.approx(1.0)


def test_eye_position_lifts_the_standing_position_to_head_height():
    """Gaze solved at the feet aims everyone at the floor."""
    eye = Placement(position=(3.0, 0.0, -2.0)).eye_position(eye_height=16.0)
    assert eye == pytest.approx((3.0, 16.0, -2.0))


def test_placement_serializes_for_the_wire():
    payload = Placement(position=(1.234567, 0.0, 0.0), label="Miku").to_dict()
    json.dumps(payload)
    assert payload["label"] == "Miku"
    assert payload["position"][0] == pytest.approx(1.235)


# ---------------------------------------------------------------------------
# Formations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("style", sorted(scene.FORMATION_PRESETS))
@pytest.mark.parametrize("count", [1, 2, 5])
def test_every_formation_places_exactly_the_requested_headcount(style, count):
    places = scene.build_formation(count, style=style)
    assert len(places) == count
    assert all(math.isfinite(c) for p in places for c in p.position)


def test_a_line_is_evenly_spaced_and_centred_on_the_origin():
    places = scene.build_formation(4, style="line", spacing=6.0)
    xs = [p.position[0] for p in places]
    assert xs == pytest.approx([-9.0, -3.0, 3.0, 9.0])
    assert sum(xs) == pytest.approx(0.0), "the group must be centred, not left-aligned"
    assert all(p.position[2] == pytest.approx(0.0) for p in places)


def test_a_single_performer_stands_dead_centre():
    assert scene.build_formation(1, style="line")[0].position == pytest.approx((0, 0, 0))


def test_the_formation_can_be_recentred_anywhere_on_stage():
    places = scene.build_formation(3, style="line", spacing=5.0, center=(10.0, 0.0, -4.0))
    assert [p.position[0] for p in places] == pytest.approx([5.0, 10.0, 15.0])
    assert all(p.position[2] == pytest.approx(-4.0) for p in places)


def test_an_arc_bows_toward_the_camera_with_the_ends_further_back():
    """That bow is the entire visual signature of the idol-group formation."""
    places = scene.build_formation(5, style="arc", depth=4.0)
    zs = [p.position[2] for p in places]
    centre = zs[len(zs) // 2]
    assert centre > zs[0] and centre > zs[-1]
    assert zs[0] == pytest.approx(zs[-1], abs=1e-6), "an arc must be symmetric"


def test_an_arc_keeps_its_neighbour_spacing_as_the_group_grows():
    """A radius that ignores headcount squashes 9 people into a 3-person arc."""
    for count in (3, 5, 9):
        places = scene.build_formation(count, style="arc", spacing=8.0)
        gaps = [
            math.dist(places[i].position, places[i + 1].position) for i in range(count - 1)
        ]
        assert min(gaps) > 5.0, f"{count} performers ended up crowded"


def test_arc_members_face_the_camera_by_default():
    assert all(p.rotation_y_deg == 0.0 for p in scene.build_formation(5, style="arc"))


def test_an_arc_can_instead_be_turned_to_follow_its_own_curve():
    places = scene.build_formation(5, style="arc", face_camera=False)
    assert places[0].rotation_y_deg != places[-1].rotation_y_deg


def test_v_and_wedge_step_in_opposite_directions():
    v = scene.build_formation(5, style="v", depth=3.0)
    wedge = scene.build_formation(5, style="wedge", depth=3.0)
    assert v[0].position[2] > v[2].position[2], "V puts the ends forward"
    assert wedge[0].position[2] < wedge[2].position[2], "wedge puts the ends back"


def test_a_circle_faces_everyone_inward():
    """The point of a circle is group dialogue; outward-facing is a mistake."""
    places = scene.build_formation(6, style="circle", spacing=8.0)
    for p in places:
        to_centre = (-p.position[0], 0.0, -p.position[2])
        length = math.hypot(to_centre[0], to_centre[2])
        if length < 1e-6:
            continue
        facing = p.facing_vector()
        dot = (facing[0] * to_centre[0] + facing[2] * to_centre[2]) / length
        assert dot > 0.9, "each performer should be looking at the middle"


def test_a_circle_is_wide_enough_that_nobody_overlaps():
    places = scene.build_formation(8, style="circle", spacing=8.0)
    for i in range(len(places)):
        for j in range(i + 1, len(places)):
            assert math.dist(places[i].position, places[j].position) > 3.0


def test_a_diagonal_gains_both_width_and_depth():
    places = scene.build_formation(4, style="diagonal", spacing=5.0, depth=3.0)
    xs = [p.position[0] for p in places]
    zs = [p.position[2] for p in places]
    assert xs == sorted(xs) and zs == sorted(zs)


def test_duo_facing_puts_two_characters_nose_to_nose():
    a, b = scene.build_formation(2, style="duo_facing", spacing=9.0)
    assert math.dist(a.position, b.position) == pytest.approx(9.0)
    assert abs(a.rotation_y_deg - b.rotation_y_deg) == pytest.approx(180.0)
    # And they must actually be pointed at each other, not merely opposed.
    to_b = (b.position[0] - a.position[0], 0.0, b.position[2] - a.position[2])
    facing = a.facing_vector()
    assert facing[0] * to_b[0] + facing[2] * to_b[2] > 0


def test_a_grid_wraps_into_rows_of_the_requested_width():
    places = scene.build_formation(6, style="grid", columns=3, spacing=5.0, depth=4.0)
    front = [p for p in places if p.position[2] == pytest.approx(0.0)]
    assert len(front) == 3
    assert all(p.position[2] < 0 for p in places[3:]), "row 2 stands behind row 1"


def test_stack_deliberately_piles_everyone_on_the_origin():
    places = scene.build_formation(3, style="stack")
    assert all(p.position == pytest.approx((0.0, 0.0, 0.0)) for p in places)


def test_wider_spacing_actually_spreads_the_group():
    tight = scene.build_formation(4, style="line", spacing=4.0)
    loose = scene.build_formation(4, style="line", spacing=12.0)
    assert loose[-1].position[0] > tight[-1].position[0]


def test_a_zero_or_negative_headcount_is_rejected():
    with pytest.raises(ValueError):
        scene.build_formation(0)
    with pytest.raises(ValueError):
        scene.build_formation(-3)


def test_unknown_formation_lists_the_alternatives():
    with pytest.raises(KeyError) as excinfo:
        scene.build_formation(4, style="pyramid_of_doom")
    assert "diagonal" in str(excinfo.value)


def test_formation_names_tolerate_spacing_and_case():
    assert scene.build_formation(2, style=" Duo-Facing ")[1].rotation_y_deg == 180.0


# ---------------------------------------------------------------------------
# Cast construction
# ---------------------------------------------------------------------------


def test_place_characters_labels_each_placement_with_the_performer_name():
    chars = cast_of("Miku", "Rin", "Len")
    assert [c.name for c in chars] == ["Miku", "Rin", "Len"]
    assert [c.placement.label for c in chars] == ["Miku", "Rin", "Len"]


def test_place_characters_attaches_model_paths_positionally():
    chars = scene.place_characters(
        ["Miku", "Rin"], model_paths=["/models/miku.pmx", "/models/rin.pmx"]
    )
    assert chars[1].model_path == "/models/rin.pmx"


def test_missing_model_paths_are_left_blank_rather_than_guessed():
    """Spec 5: never invent an asset path -- ask the user for it."""
    chars = scene.place_characters(["Miku", "Rin"], model_paths=["/models/miku.pmx"])
    assert chars[1].model_path == ""


def test_character_serializes_with_a_motion_summary_not_the_motion():
    c = cast_of("Miku")[0]
    c.motion = walk_motion()
    payload = c.to_dict()
    json.dumps(payload)
    assert payload["has_motion"] is True
    assert payload["motion_frames"] == len(c.motion.bone_frames)


# ---------------------------------------------------------------------------
# Offsetting a motion onto a placement
# ---------------------------------------------------------------------------


def test_only_the_root_bone_receives_the_world_offset():
    """The critical invariant: offsetting every bone would break physics and IK."""
    placement = Placement(position=(10.0, 0.0, -3.0))
    out = scene.offset_motion_to_placement(walk_motion(), placement)

    roots = [f for f in out.bone_frames if f.name == "全ての親"]
    others = [f for f in out.bone_frames if f.name != "全ての親"]
    assert all(f.position[0] == pytest.approx(10.0) for f in roots)
    assert all(f.position[2] in (pytest.approx(-3.0), pytest.approx(2.0)) for f in roots)

    original = {(f.name, f.frame): f.position for f in walk_motion().bone_frames}
    for f in others:
        assert f.position == pytest.approx(original[(f.name, f.frame)])


def test_the_offset_is_added_to_existing_root_translation_not_replacing_it():
    """A motion that walks forward must still walk forward from its new mark."""
    out = scene.offset_motion_to_placement(walk_motion(), Placement(position=(0.0, 0.0, 20.0)))
    roots = sorted((f for f in out.bone_frames if f.name == "全ての親"), key=lambda f: f.frame)
    assert roots[0].position[2] == pytest.approx(20.0)
    assert roots[-1].position[2] == pytest.approx(25.0)


def test_a_motion_without_a_root_track_gets_one_synthesised():
    """Otherwise the placement is silently discarded and everyone stands at origin."""
    motion = VmdMotion(model_name="x")
    motion.bone_frames.append(make_bone_frame("上半身", 0))
    out = scene.offset_motion_to_placement(motion, Placement(position=(5.0, 0.0, 5.0)))
    root = next(f for f in out.bone_frames if f.name == "全ての親")
    assert root.position == pytest.approx((5.0, 0.0, 5.0))


def test_a_motion_keyed_only_on_centre_uses_centre_as_the_root():
    motion = VmdMotion(model_name="x")
    motion.bone_frames.append(make_bone_frame("センター", 0, position=(0.0, 1.0, 0.0)))
    out = scene.offset_motion_to_placement(motion, Placement(position=(4.0, 0.0, 0.0)))
    centre = next(f for f in out.bone_frames if f.name == "センター")
    assert centre.position == pytest.approx((4.0, 1.0, 0.0))


def test_rotating_a_placement_yaws_the_root_only():
    out = scene.offset_motion_to_placement(walk_motion(), Placement(rotation_y_deg=90.0))
    root = next(f for f in out.bone_frames if f.name == "全ての親")
    assert root.rotation != pytest.approx((0.0, 0.0, 0.0, 1.0))
    ik = next(f for f in out.bone_frames if f.name == "左足ＩＫ")
    assert ik.rotation == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_a_frame_offset_delays_the_whole_performance_including_morphs():
    out = scene.offset_motion_to_placement(walk_motion(), Placement(), frame_offset=100)
    assert min(f.frame for f in out.bone_frames) == 100
    assert [m.frame for m in out.morph_frames] == [110]


def test_offsetting_does_not_mutate_the_source_motion():
    """Four characters commonly share one source clip; aliasing would corrupt it."""
    source = walk_motion()
    before = [(f.name, f.frame, f.position) for f in source.bone_frames]
    scene.offset_motion_to_placement(source, Placement(position=(9.0, 0.0, 9.0)))
    assert [(f.name, f.frame, f.position) for f in source.bone_frames] == before


def test_the_offset_result_is_grouped_by_bone_and_sorted_within_each_track():
    """VMD stores keys per bone, and MMD prefers each track in frame order.

    A globally frame-sorted list would be wrong here -- the ordering contract is
    (bone name, frame), which is what :meth:`VmdMotion.sort` guarantees.
    """
    out = scene.offset_motion_to_placement(walk_motion(), Placement(), frame_offset=5)
    keys = [(f.name, f.frame) for f in out.bone_frames]
    assert keys == sorted(keys)

    per_bone: dict[str, list[int]] = {}
    for name, frame in keys:
        per_bone.setdefault(name, []).append(frame)
    for frames in per_bone.values():
        assert frames == sorted(frames)


# ---------------------------------------------------------------------------
# Timeline alignment
# ---------------------------------------------------------------------------


def test_sync_points_shift_everyone_so_their_beats_coincide():
    """Four separately-authored dances must hit the chorus together."""
    chars = cast_of("A", "B", "C")
    result = scene.align_timelines(chars, sync_points={"A": 0, "B": 30, "C": 12})
    offsets = result["offsets"]
    # After shifting, every character's own sync frame lands on the same absolute frame.
    assert offsets["A"] + 0 == offsets["B"] + 30 == offsets["C"] + 12


def test_the_earliest_character_is_delayed_the_most():
    result = scene.align_timelines(cast_of("A", "B"), sync_points={"A": 0, "B": 45})
    assert result["offsets"]["A"] == 45
    assert result["offsets"]["B"] == 0


def test_without_sync_points_each_characters_own_start_frame_is_kept():
    chars = cast_of("A", "B")
    chars[1].start_frame = 60
    assert scene.align_timelines(chars)["offsets"] == {"A": 0, "B": 60}


def test_a_character_missing_from_the_sync_table_keeps_its_own_start():
    chars = cast_of("A", "B")
    chars[1].start_frame = 20
    result = scene.align_timelines(chars, sync_points={"A": 10})
    assert result["offsets"]["B"] == 20


def test_total_length_accounts_for_the_shift():
    chars = cast_of("A", "B")
    chars[0].motion = walk_motion()          # 30 frames long
    chars[1].motion = walk_motion()
    result = scene.align_timelines(chars, sync_points={"A": 0, "B": 40})
    assert result["total_frames"] == 30 + 40


def test_aligning_an_empty_cast_is_not_an_error():
    result = scene.align_timelines([])
    assert result["offsets"] == {} and result["total_frames"] == 0


def test_sync_alignment_explains_itself():
    result = scene.align_timelines(cast_of("A", "B"), sync_points={"A": 0, "B": 30})
    assert any("30" in n for n in result["notes"])


# ---------------------------------------------------------------------------
# Gaze between characters
# ---------------------------------------------------------------------------


def test_mutual_gaze_keys_both_characters():
    a, b = cast_of("A", "B", style="duo_facing")
    out = scene.build_mutual_gaze(a, b, 0, 60, mode="mutual")
    assert set(out) == {"A", "B"}
    assert out["A"].bone_frames and out["B"].bone_frames


def test_gaze_is_split_across_eyes_head_and_neck_not_dumped_on_one_bone():
    """Spec 4.3's golden ratio -- all-head rotation reads as an owl.

    The cast stands in a line, not face to face: two characters who already
    point at each other need *no* rotation, which would make this vacuous.
    """
    a, b = cast_of("A", "B", style="line", spacing=20.0)
    out = scene.build_mutual_gaze(a, b, 0, 60, mode="mutual")
    assert {f.name for f in out["A"].bone_frames} <= {"両目", "頭", "首"}
    assert len({f.name for f in out["A"].bone_frames}) >= 2


def test_a_character_to_their_left_produces_the_opposite_turn_to_one_on_the_right():
    left, centre, right = cast_of("L", "C", "R", style="line", spacing=10.0)
    look_left = scene.build_mutual_gaze(centre, left, 0, 30, mode="one_way")["C"]
    look_right = scene.build_mutual_gaze(centre, right, 0, 30, mode="one_way")["C"]
    y_left = next(f for f in look_left.bone_frames if f.name == "頭").rotation[1]
    y_right = next(f for f in look_right.bone_frames if f.name == "頭").rotation[1]
    assert y_left * y_right < 0, "looking left and right must not turn the same way"


def test_one_way_gaze_leaves_the_other_character_neutral():
    a, b = cast_of("A", "B", style="duo_facing")
    out = scene.build_mutual_gaze(a, b, 0, 60, mode="one_way")
    assert all(
        f.rotation == pytest.approx((0.0, 0.0, 0.0, 1.0)) for f in out["B"].bone_frames
    )


def test_a_glance_returns_to_neutral_by_the_end():
    """チラ見: the whole gesture is that it *ends*."""
    a, b = cast_of("A", "B", style="duo_facing")
    out = scene.build_mutual_gaze(a, b, 0, 90, mode="glance")
    last = max(out["A"].bone_frames, key=lambda f: f.frame)
    assert last.frame == 90
    finals = [f for f in out["A"].bone_frames if f.frame == 90]
    assert all(f.rotation == pytest.approx((0.0, 0.0, 0.0, 1.0)) for f in finals)


def test_a_glance_actually_looks_somewhere_in_the_middle():
    # Side by side, so the glance is a real head turn rather than a no-op.
    a, b = cast_of("A", "B", style="line", spacing=20.0)
    out = scene.build_mutual_gaze(a, b, 0, 90, mode="glance")
    mid = [f for f in out["A"].bone_frames if 0 < f.frame < 90]
    assert any(f.rotation != pytest.approx((0.0, 0.0, 0.0, 1.0)) for f in mid)


def test_avoid_breaks_eye_contact_only_after_the_break_frame():
    """目を逸らす: they must be looking at each other first, or there is nothing to break."""
    a, b = cast_of("A", "B", style="duo_facing")
    out = scene.build_mutual_gaze(a, b, 0, 120, mode="avoid", break_frame=60)
    b_frames = sorted(out["B"].bone_frames, key=lambda f: f.frame)
    before = [f for f in b_frames if f.frame <= 60 and f.name == "頭"]
    after = [f for f in b_frames if f.frame > 60 and f.name == "頭"]
    assert before and after
    assert before[0].rotation != pytest.approx(after[-1].rotation)


def test_avoid_keeps_the_other_character_still_watching():
    a, b = cast_of("A", "B", style="duo_facing")
    out = scene.build_mutual_gaze(a, b, 0, 120, mode="avoid", break_frame=60)
    assert max(f.frame for f in out["A"].bone_frames) == 120


def test_avoid_defaults_its_break_to_the_middle_of_the_span():
    a, b = cast_of("A", "B", style="duo_facing")
    out = scene.build_mutual_gaze(a, b, 0, 100, mode="avoid")
    assert any(f.frame == 50 for f in out["B"].bone_frames)


def test_gaze_frames_come_out_sorted_per_bone_track():
    a, b = cast_of("A", "B", style="line", spacing=20.0)
    for motion in scene.build_mutual_gaze(a, b, 0, 90, mode="glance").values():
        keys = [(f.name, f.frame) for f in motion.bone_frames]
        assert keys == sorted(keys), "VMD ordering is (bone name, frame)"
        per_bone: dict[str, list[int]] = {}
        for name, frame in keys:
            per_bone.setdefault(name, []).append(frame)
        for frames in per_bone.values():
            assert frames == sorted(frames)


def test_an_unknown_gaze_mode_is_rejected_with_the_valid_ones():
    a, b = cast_of("A", "B", style="duo_facing")
    with pytest.raises(KeyError) as excinfo:
        scene.build_mutual_gaze(a, b, 0, 60, mode="smoulder")
    assert "glance" in str(excinfo.value)


def test_group_gaze_at_a_world_point_covers_the_whole_cast():
    chars = cast_of("A", "B", "C")
    out = scene.build_group_gaze(chars, (0.0, 16.0, 30.0), 0, 60)
    assert set(out) == {"A", "B", "C"}


def test_group_gaze_at_a_cast_member_excludes_that_member():
    """Nobody needs a key telling them to look at themselves."""
    chars = cast_of("A", "B", "C")
    out = scene.build_group_gaze(chars, "B", 0, 60)
    assert set(out) == {"A", "C"}


def test_group_head_turns_are_staggered_so_the_crowd_is_not_robotic():
    chars = cast_of("A", "B", "C")
    out = scene.build_group_gaze(chars, (0.0, 16.0, 30.0), 0, 60, stagger_frames=4)
    starts = [min(f.frame for f in m.bone_frames) for m in out.values()]
    assert len(set(starts)) == 3


def test_stagger_can_be_switched_off_for_a_synchronised_snap():
    chars = cast_of("A", "B", "C")
    out = scene.build_group_gaze(chars, (0.0, 16.0, 30.0), 0, 60, stagger_frames=0)
    starts = {min(f.frame for f in m.bone_frames) for m in out.values()}
    assert starts == {0}


def test_group_gaze_holds_the_look_to_the_end_frame():
    chars = cast_of("A", "B")
    out = scene.build_group_gaze(chars, (0.0, 16.0, 30.0), 0, 90)
    assert all(max(f.frame for f in m.bone_frames) == 90 for m in out.values())


def test_group_gaze_at_a_stranger_names_the_cast_in_the_error():
    with pytest.raises(KeyError) as excinfo:
        scene.build_group_gaze(cast_of("A", "B"), "Teto", 0, 60)
    assert "'A'" in str(excinfo.value) or "A" in str(excinfo.value)


# ---------------------------------------------------------------------------
# External parent (外部親)
# ---------------------------------------------------------------------------


def test_an_external_parent_plan_is_never_applied_automatically():
    """Spec 4.4/5: 外部親 lives in the .pmm; we hand over a checklist."""
    plan = scene.build_external_parent_plan(
        [ExternalParentLink(frame=0, child_model="Mic", parent_model="Miku", parent_bone="右手先")]
    )
    payload = plan.to_dict()
    assert payload["applied"] is False and payload["requires_user_approval"] is True
    assert payload["instructions"], "the user has to be told what to click"


def test_every_instruction_names_the_panel_the_model_and_the_bone():
    link = ExternalParentLink(
        frame=42, child_model="Mic", parent_model="Miku", parent_bone="右手先",
        reason="Miku picks up the mic",
    )
    text = link.instruction()
    assert "42" in text and "Mic" in text and "Miku" in text and "右手先" in text
    assert "外部親" in text


def test_a_link_with_no_parent_is_a_release_back_to_world_space():
    link = ExternalParentLink(frame=90, child_model="Mic")
    assert link.is_release
    assert "none" in link.instruction().lower()


def test_links_are_reported_in_frame_order_regardless_of_input_order():
    plan = scene.build_external_parent_plan(
        [
            ExternalParentLink(frame=90, child_model="Mic"),
            ExternalParentLink(frame=10, child_model="Mic", parent_model="Miku"),
        ]
    )
    assert [link.frame for link in plan.sorted_links()] == [10, 90]


def test_two_registrations_for_one_child_on_one_frame_are_flagged():
    """MMD silently keeps the last one; silence here loses a prop mid-shot."""
    plan = scene.build_external_parent_plan(
        [
            ExternalParentLink(frame=30, child_model="Mic", parent_model="Miku"),
            ExternalParentLink(frame=30, child_model="Mic", parent_model="Rin"),
        ]
    )
    assert any("frame 30" in w for w in plan.warnings)


def test_a_parenting_cycle_is_detected():
    """A parented to B while B is parented to A evaluates to garbage in MMD."""
    plan = scene.build_external_parent_plan(
        [
            ExternalParentLink(frame=0, child_model="A", parent_model="B"),
            ExternalParentLink(frame=0, child_model="B", parent_model="A"),
        ]
    )
    assert any("cycle" in w for w in plan.warnings)


def test_a_release_breaks_the_cycle_and_silences_the_warning():
    plan = scene.build_external_parent_plan(
        [
            ExternalParentLink(frame=0, child_model="A", parent_model="B"),
            ExternalParentLink(frame=10, child_model="A"),          # release
            ExternalParentLink(frame=20, child_model="B", parent_model="A"),
        ]
    )
    assert not any("cycle" in w for w in plan.warnings)


def test_a_plain_chain_is_not_mistaken_for_a_cycle():
    plan = scene.build_external_parent_plan(
        [
            ExternalParentLink(frame=0, child_model="Ribbon", parent_model="Hat"),
            ExternalParentLink(frame=0, child_model="Hat", parent_model="Miku"),
        ]
    )
    assert not any("cycle" in w for w in plan.warnings)


def test_the_plan_warns_about_the_one_frame_pop():
    """Not keying 全ての親 at the switch is the classic 外部親 bug."""
    plan = scene.build_external_parent_plan(
        [ExternalParentLink(frame=0, child_model="Mic", parent_model="Miku")]
    )
    assert any("全ての親" in n for n in plan.notes)


def test_the_plan_summary_shows_warnings_to_the_reviewer():
    plan = scene.build_external_parent_plan(
        [
            ExternalParentLink(frame=0, child_model="A", parent_model="B"),
            ExternalParentLink(frame=0, child_model="B", parent_model="A"),
        ]
    )
    assert "!" in plan.human_summary()


# ---------------------------------------------------------------------------
# Hand-off
# ---------------------------------------------------------------------------


def test_a_handoff_registers_the_grab_and_the_transfer():
    plan = scene.build_handoff(
        HandoffSpec(prop_model="Mic", giver="Miku", receiver="Rin",
                    grab_frame=0, release_frame=60)
    )
    links = plan.sorted_links()
    assert [link.frame for link in links] == [0, 60]
    assert links[0].parent_model == "Miku"
    assert links[1].parent_model == "Rin"


def test_the_transfer_is_keyed_exactly_on_the_release_frame():
    """One frame of gap and the prop teleports to world origin and flickers."""
    plan = scene.build_handoff(
        HandoffSpec(prop_model="Mic", giver="A", receiver="B",
                    grab_frame=10, release_frame=70)
    )
    assert any(link.frame == 70 and link.parent_model == "B" for link in plan.links)
    assert not any(link.is_release for link in plan.links)


def test_dropping_the_prop_adds_a_release_to_world_space():
    plan = scene.build_handoff(
        HandoffSpec(prop_model="Mic", giver="Miku", grab_frame=0,
                    release_frame=60, drop_to_world=True)
    )
    releases = [link for link in plan.links if link.is_release]
    assert len(releases) == 1
    assert releases[0].frame == 75, "default settle is 15 frames after release"


def test_the_settle_frame_can_be_set_explicitly():
    plan = scene.build_handoff(
        HandoffSpec(prop_model="Mic", giver="Miku", grab_frame=0, release_frame=60,
                    drop_to_world=True, settle_frame=200)
    )
    assert [link.frame for link in plan.links if link.is_release] == [200]


def test_a_handoff_with_no_receiver_is_just_a_hold():
    plan = scene.build_handoff(
        HandoffSpec(prop_model="Mic", giver="Miku", grab_frame=0, release_frame=60)
    )
    assert len(plan.links) == 1


def test_an_impossibly_fast_handoff_is_flagged_as_a_teleport():
    plan = scene.build_handoff(
        HandoffSpec(prop_model="Mic", giver="A", receiver="B",
                    grab_frame=0, release_frame=2)
    )
    assert any("teleport" in w for w in plan.warnings)


def test_a_comfortable_handoff_window_produces_no_warning():
    plan = scene.build_handoff(
        HandoffSpec(prop_model="Mic", giver="A", receiver="B",
                    grab_frame=0, release_frame=30)
    )
    assert plan.warnings == []


def test_releasing_before_grabbing_is_rejected():
    with pytest.raises(ValueError):
        scene.build_handoff(
            HandoffSpec(prop_model="Mic", giver="A", receiver="B",
                        grab_frame=90, release_frame=10)
        )


def test_the_handoff_plan_reminds_the_user_to_key_the_root():
    plan = scene.build_handoff(
        HandoffSpec(prop_model="Mic", giver="A", receiver="B",
                    grab_frame=0, release_frame=40)
    )
    assert any("全ての親" in n and "0" in n and "40" in n for n in plan.notes)


# ---------------------------------------------------------------------------
# Self-documentation
# ---------------------------------------------------------------------------


def test_describe_formations_is_complete_and_serialisable():
    doc = scene.describe_formations()
    json.dumps(doc)
    assert set(doc["formations"]) == set(scene.FORMATION_PRESETS)
    assert set(doc["gaze_modes"]) == {"mutual", "one_way", "glance", "avoid"}


def test_every_documented_gaze_mode_actually_works():
    a, b = cast_of("A", "B", style="duo_facing")
    for mode in scene.describe_formations()["gaze_modes"]:
        scene.build_mutual_gaze(a, b, 0, 60, mode=mode)


def test_the_documentation_states_the_root_only_placement_rule():
    """It is the rule an implementing AI is most likely to break."""
    notes = " ".join(scene.describe_formations()["notes"])
    assert "全ての親" in notes
    assert "外部親" in notes
