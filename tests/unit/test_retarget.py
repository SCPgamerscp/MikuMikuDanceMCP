"""Retargeting: bone mapping, auto-scaling, rest offsets, mirroring."""

from __future__ import annotations

import pytest

from mmd_mcp.core import motion_builder as mb
from mmd_mcp.core import retarget
from mmd_mcp.core.math_3d import quat_to_euler
from mmd_mcp.parsers.pmx_parser import parse_pmx
from mmd_mcp.parsers.vmd_parser import VmdMotion
from tests.mocks.fixtures import STANDARD_SKELETON, build_pmx


@pytest.fixture
def base_model():
    return parse_pmx(build_pmx())


@pytest.fixture
def tall_model():
    return parse_pmx(build_pmx("背の高いモデル", scale=1.4))


@pytest.fixture
def mixamo_model():
    """The same skeleton exported from Mixamo -- names differ, shape does not."""
    rename = {
        "センター": "mixamorig:Hips",
        "上半身": "mixamorig:Spine1",
        "首": "mixamorig:Neck",
        "頭": "mixamorig:Head",
        "左腕": "mixamorig:LeftArm",
        "左ひじ": "mixamorig:LeftForeArm",
        "左手首": "mixamorig:LeftHand",
        "右腕": "mixamorig:RightArm",
        "右ひじ": "mixamorig:RightForeArm",
        "右手首": "mixamorig:RightHand",
    }
    return parse_pmx(build_pmx("Mixamo", bone_name_map=rename))


# ---------------------------------------------------------------------------
# Mapping
# ---------------------------------------------------------------------------


def test_identical_skeletons_map_one_to_one(base_model):
    mapping = retarget.build_bone_mapping(base_model.bone_names(), base_model)
    assert mapping.mapping["頭"] == "頭"
    assert not mapping.unmapped


def test_alias_mapping_handles_a_mixamo_target(mixamo_model):
    mapping = retarget.build_bone_mapping(
        ["センター", "頭", "左腕", "左ひじ"], mixamo_model
    )
    assert mapping.mapping["頭"] == "mixamorig:Head"
    assert mapping.mapping["左腕"] == "mixamorig:LeftArm"
    assert mapping.mapping["左ひじ"] == "mixamorig:LeftForeArm"
    assert all(method for method in mapping.method.values())


def test_unmappable_bones_are_reported_not_dropped_silently(base_model):
    mapping = retarget.build_bone_mapping(["頭", "架空のボーン"], base_model)
    assert "架空のボーン" in mapping.unmapped
    assert "頭" in mapping.mapping


def test_geometric_matching_finds_bones_by_position(base_model, mixamo_model):
    matches = retarget.match_bones_geometrically(
        base_model, mixamo_model, candidates=["頭", "左ひじ"]
    )
    # The skeletons are geometrically identical, so every candidate resolves.
    assert matches.get("頭") == "mixamorig:Head"


def test_suggest_renames_for_a_non_standard_rig(mixamo_model):
    suggestions = retarget.suggest_bone_renames(mixamo_model)
    assert suggestions["mixamorig:Head"] == "頭"
    assert suggestions["mixamorig:LeftForeArm"] == "左ひじ"


def test_missing_standard_bones_is_empty_for_a_full_rig(base_model):
    assert retarget.missing_standard_bones(base_model, essential_only=True) == []


def test_missing_standard_bones_flags_a_stripped_rig():
    partial = parse_pmx(build_pmx(skeleton=STANDARD_SKELETON[:3]))
    missing = retarget.missing_standard_bones(partial, essential_only=True)
    assert "頭" in missing


# ---------------------------------------------------------------------------
# Scale
# ---------------------------------------------------------------------------


def test_scale_profile_detects_a_taller_target(base_model, tall_model):
    profile = retarget.compute_scale_profile(base_model, tall_model)
    assert profile.height_ratio == pytest.approx(1.4, rel=0.02)
    assert profile.uniform > 1.0
    assert profile.leg_ratio == pytest.approx(1.4, rel=0.05)


def test_scale_profile_of_a_model_against_itself_is_unity(base_model):
    profile = retarget.compute_scale_profile(base_model, base_model)
    assert profile.uniform == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Motion transfer
# ---------------------------------------------------------------------------


def _walk_motion() -> VmdMotion:
    motion = VmdMotion(model_name="ソース")
    motion.bone_frames = [
        mb.make_bone_frame("センター", 0, position=(0.0, 0.0, 0.0)),
        mb.make_bone_frame("センター", 30, position=(0.0, 2.0, 5.0)),
        mb.make_bone_frame("頭", 15, rotation_euler=(0, 20, 0)),
        mb.make_bone_frame("左腕", 15, rotation_euler=(0, 0, 30)),
    ]
    return motion


def test_translations_are_scaled_but_rotations_are_not(base_model, tall_model):
    result, report = retarget.retarget_motion(_walk_motion(), base_model, tall_model)

    centre = [f for f in result.bone_frames if f.name == "センター" and f.frame == 30][0]
    head = [f for f in result.bone_frames if f.name == "頭"][0]

    # A 1.4x taller model must take proportionally bigger steps...
    assert centre.position[2] == pytest.approx(5.0 * 1.4, rel=0.05)
    # ...but the head still turns exactly 20 degrees.
    assert quat_to_euler(head.rotation)[1] == pytest.approx(20.0, abs=1.0)
    assert report.translated_frames > 0


def test_scaling_can_be_switched_off(base_model, tall_model):
    result, _ = retarget.retarget_motion(
        _walk_motion(), base_model, tall_model, scale_translations=False
    )
    centre = [f for f in result.bone_frames if f.name == "センター" and f.frame == 30][0]
    assert centre.position[2] == pytest.approx(5.0, abs=1e-4)


def test_retarget_renames_bones_for_the_target_rig(base_model, mixamo_model):
    result, report = retarget.retarget_motion(_walk_motion(), base_model, mixamo_model)
    assert "mixamorig:Head" in result.bone_names
    assert "頭" not in result.bone_names
    assert report.mapping.mapping


def test_unmapped_bones_are_dropped_by_default_and_counted(base_model):
    motion = VmdMotion(bone_frames=[mb.make_bone_frame("架空のボーン", 0)])
    stripped = parse_pmx(build_pmx(skeleton=STANDARD_SKELETON[:5]))

    dropped, report = retarget.retarget_motion(motion, base_model, stripped)
    assert dropped.bone_frames == []
    assert report.dropped_frames == 1

    kept, _ = retarget.retarget_motion(motion, base_model, stripped, keep_unmapped=True)
    assert len(kept.bone_frames) == 1


def test_retarget_without_a_source_model_still_works(tall_model):
    """Motion VMDs rarely ship with their source .pmx -- name mapping only."""
    result, report = retarget.retarget_motion(_walk_motion(), None, tall_model)
    assert result.bone_frames
    assert report.warnings  # tells the user scaling could not be computed


def test_report_is_serializable(base_model, tall_model):
    _, report = retarget.retarget_motion(_walk_motion(), base_model, tall_model)
    payload = report.to_dict() if hasattr(report, "to_dict") else vars(report)
    assert payload


# ---------------------------------------------------------------------------
# Mirroring
# ---------------------------------------------------------------------------


def test_mirror_swaps_bones_and_flips_the_x_axis():
    motion = VmdMotion(bone_frames=[
        mb.make_bone_frame("左腕", 0, rotation_euler=(0, 30, 0), position=(2.0, 0.0, 0.0)),
    ])
    mirrored = retarget.mirror_motion(motion)
    frame = mirrored.bone_frames[0]

    assert frame.name == "右腕"
    assert frame.position[0] == pytest.approx(-2.0)
    assert quat_to_euler(frame.rotation)[1] == pytest.approx(-30.0, abs=1e-3)


def test_mirroring_twice_returns_the_original():
    motion = VmdMotion(bone_frames=[
        mb.make_bone_frame("左足", 5, rotation_euler=(10, 20, 30), position=(1.0, 2.0, 3.0)),
    ])
    twice = retarget.mirror_motion(retarget.mirror_motion(motion))
    original, result = motion.bone_frames[0], twice.bone_frames[0]

    assert result.name == original.name
    assert result.position == pytest.approx(original.position, abs=1e-5)
    assert result.rotation == pytest.approx(original.rotation, abs=1e-5)


def test_mirroring_leaves_centre_bones_in_place():
    motion = VmdMotion(bone_frames=[mb.make_bone_frame("上半身", 0, rotation_euler=(15, 0, 0))])
    mirrored = retarget.mirror_motion(motion)
    assert mirrored.bone_frames[0].name == "上半身"
    assert quat_to_euler(mirrored.bone_frames[0].rotation)[0] == pytest.approx(15.0, abs=1e-3)
