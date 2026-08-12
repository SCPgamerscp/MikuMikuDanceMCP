"""Bone/morph name normalization -- the layer that makes non-standard rigs work.

A wrong answer here is invisible: the motion loads, no error appears, and the
character simply does not move the limb you asked about.
"""

from __future__ import annotations

import pytest

from mmd_mcp.core import bone_names as bn


# ---------------------------------------------------------------------------
# Canonical Japanese names
# ---------------------------------------------------------------------------


def test_standard_japanese_names_pass_through():
    for name in ("センター", "上半身", "頭", "左腕", "右足ＩＫ"):
        assert bn.normalize_bone_name(name) == name
        assert bn.is_standard_bone(name)


def test_english_mmd_names_map_to_japanese():
    assert bn.normalize_bone_name("center") == "センター"
    assert bn.normalize_bone_name("head") == "頭"
    assert bn.normalize_bone_name("upper body") == "上半身"


def test_case_and_whitespace_are_ignored():
    assert bn.normalize_bone_name("  HEAD  ") == "頭"
    assert bn.normalize_bone_name("LeftArm") == bn.normalize_bone_name("leftarm")


# ---------------------------------------------------------------------------
# Third-party rigs
# ---------------------------------------------------------------------------


def test_vroid_bone_names():
    assert bn.normalize_bone_name("J_Bip_L_UpperArm") == "左腕"
    assert bn.normalize_bone_name("J_Bip_C_Head") == "頭"


@pytest.mark.parametrize(
    "source,expected",
    [
        ("LeftArm", "左腕"),          # Mixamo: "Arm" is the UPPER arm
        ("LeftForeArm", "左ひじ"),
        ("LeftHand", "左手首"),
        ("LeftUpLeg", "左足"),        # Mixamo: thigh
        ("LeftLeg", "左ひざ"),        # Mixamo: shin -- NOT the thigh
        ("LeftFoot", "左足首"),
        ("RightForeArm", "右ひじ"),
        ("Hips", "センター"),
        ("Spine1", "上半身"),
    ],
)
def test_mixamo_names(source, expected):
    assert bn.normalize_bone_name(source) == expected


def test_exporter_prefixes_are_stripped():
    assert bn.normalize_bone_name("mixamorig:LeftArm") == "左腕"
    assert bn.normalize_bone_name("mixamorig1:Head") == "頭"
    assert bn.normalize_bone_name("Armature|Hips") == "センター"


def test_separators_are_collapsed():
    assert bn.normalize_bone_name("Left_Upper_Arm") == "左腕"
    assert bn.normalize_bone_name("left-upper-arm") == "左腕"


def test_finger_bones():
    assert bn.normalize_bone_name("LeftHandIndex1") == "左人指1"


def test_unknown_names_return_none_rather_than_guessing():
    """Guessing is worse than admitting defeat: the tool layer asks the user."""
    assert bn.normalize_bone_name("nonsense_bone") is None
    assert bn.normalize_bone_name("") is None


# ---------------------------------------------------------------------------
# Mirroring
# ---------------------------------------------------------------------------


def test_mirror_swaps_left_and_right():
    assert bn.mirror_bone_name("左腕") == "右腕"
    assert bn.mirror_bone_name("右足ＩＫ") == "左足ＩＫ"
    assert bn.mirror_bone_name("左手首") == "右手首"


def test_mirror_of_a_centre_bone_is_itself():
    for name in ("センター", "上半身", "頭", "全ての親"):
        assert bn.mirror_bone_name(name) == name


def test_mirror_is_an_involution():
    for name in ("左腕", "右ひじ", "左足首"):
        assert bn.mirror_bone_name(bn.mirror_bone_name(name)) == name


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def test_body_groups_resolve_to_real_bones():
    upper = bn.resolve_bone_group("upper_body")
    assert upper
    assert all(bn.is_standard_bone(b) for b in upper)


def test_group_aliases_and_unknown_groups():
    assert bn.resolve_bone_group("arms")
    with pytest.raises(KeyError):
        bn.resolve_bone_group("tentacles")


# ---------------------------------------------------------------------------
# Morphs
# ---------------------------------------------------------------------------


def test_morph_normalization():
    assert bn.normalize_morph_name("a") == "あ"
    assert bn.normalize_morph_name("blink") == "まばたき"
    assert bn.normalize_morph_name("あ") == "あ"


def test_vowel_morphs_share_one_exclusive_group():
    groups = {bn.morph_group_of(v) for v in ("あ", "い", "う", "え", "お")}
    assert len(groups) == 1
    assert groups.pop() is not None


def test_exclusive_groups_exist_for_mouth_and_eyes():
    """These are what stop the face mesh from tearing at total weight > 1."""
    assert bn.EXCLUSIVE_MORPH_GROUPS
    all_members = {m for members in bn.EXCLUSIVE_MORPH_GROUPS.values() for m in members}
    assert "あ" in all_members


def test_emotion_morph_table_covers_the_basics():
    for emotion in ("joy", "anger", "sad", "surprise"):
        assert emotion in bn.EMOTION_MORPHS
        assert bn.EMOTION_MORPHS[emotion]
