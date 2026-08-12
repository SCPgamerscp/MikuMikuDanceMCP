"""Standard MMD bone/morph vocabulary and the alias table for non-standard rigs.

MMD's *de facto* standard bone names are Japanese. Models exported from VRoid,
Blender/Rigify, Mixamo/Biped or MMD-English editions use entirely different
names, which is why a plain name match fails on so many models. The alias map
below plus geometric fallback (see :mod:`mmd_mcp.core.retarget`) is what makes
motion sharing work across rigs.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard bones (semantic key -> canonical Japanese MMD name)
# ---------------------------------------------------------------------------

STANDARD_BONES: dict[str, str] = {
    "root": "全ての親",
    "center": "センター",
    "groove": "グルーブ",
    "waist": "腰",
    "lower_body": "下半身",
    "upper_body": "上半身",
    "upper_body2": "上半身2",
    "neck": "首",
    "head": "頭",
    "eye_l": "左目",
    "eye_r": "右目",
    "eyes": "両目",
    "shoulder_l": "左肩",
    "shoulder_r": "右肩",
    "arm_l": "左腕",
    "arm_r": "右腕",
    "elbow_l": "左ひじ",
    "elbow_r": "右ひじ",
    "wrist_l": "左手首",
    "wrist_r": "右手首",
    "leg_l": "左足",
    "leg_r": "右足",
    "knee_l": "左ひざ",
    "knee_r": "右ひざ",
    "ankle_l": "左足首",
    "ankle_r": "右足首",
    "toe_l": "左つま先",
    "toe_r": "右つま先",
    "leg_ik_l": "左足ＩＫ",
    "leg_ik_r": "右足ＩＫ",
    "toe_ik_l": "左つま先ＩＫ",
    "toe_ik_r": "右つま先ＩＫ",
    "leg_d_l": "左足D",
    "leg_d_r": "右足D",
    "knee_d_l": "左ひざD",
    "knee_d_r": "右ひざD",
    "ankle_d_l": "左足首D",
    "ankle_d_r": "右足首D",
}

#: Finger bones, generated because there are 30 of them.
_FINGER_JP = {"thumb": "親指", "index": "人指", "middle": "中指", "ring": "薬指", "pinky": "小指"}
for _side_key, _side_jp in (("l", "左"), ("r", "右")):
    for _fkey, _fjp in _FINGER_JP.items():
        for _seg in (0, 1, 2, 3):
            if _fkey == "thumb" and _seg == 3:
                continue
            if _fkey != "thumb" and _seg == 0:
                continue
            STANDARD_BONES[f"{_fkey}{_seg}_{_side_key}"] = f"{_side_jp}{_fjp}{_seg}"

#: Reverse lookup: canonical Japanese name -> semantic key.
CANONICAL_TO_KEY: dict[str, str] = {v: k for k, v in STANDARD_BONES.items()}


# ---------------------------------------------------------------------------
# Alias table: any known spelling -> canonical Japanese name
# ---------------------------------------------------------------------------

def _aliases() -> dict[str, str]:
    table: dict[str, str] = {}

    def add(canonical: str, *names: str) -> None:
        for n in names:
            table[n.lower()] = canonical
        table[canonical.lower()] = canonical

    # --- torso
    add("全ての親", "root", "all parents", "master", "全ての親", "全親", "Root", "ParentNode")
    add("センター", "center", "Center", "センター", "Hips", "hips", "J_Bip_C_Hips", "Bip01")
    add("グルーブ", "groove", "Groove", "グルーブ")
    add("腰", "waist", "Waist", "腰", "Spine")
    add("下半身", "lower body", "LowerBody", "lower_body", "下半身", "J_Bip_C_Spine")
    add("上半身", "upper body", "UpperBody", "upper_body", "上半身", "Chest", "spine1",
        "Bip01 Spine1", "J_Bip_C_Chest")
    add("上半身2", "upper body2", "UpperBody2", "上半身2", "UpperChest", "spine2",
        "Bip01 Spine2", "J_Bip_C_UpperChest")
    add("首", "neck", "Neck", "首", "Bip01 Neck", "J_Bip_C_Neck")
    add("頭", "head", "Head", "頭", "Bip01 Head", "J_Bip_C_Head")
    add("両目", "eyes", "両目", "Eyes")
    add("左目", "eye_L", "左目", "LeftEye", "J_Adj_L_FaceEye")
    add("右目", "eye_R", "右目", "RightEye", "J_Adj_R_FaceEye")

    # --- arms
    for side_jp, side_en, side_up in (("左", "L", "Left"), ("右", "R", "Right")):
        add(f"{side_jp}肩", f"shoulder_{side_en}", f"{side_jp}肩", f"{side_up}Shoulder",
            f"Bip01 {side_up[0]} Clavicle", f"J_Bip_{side_en}_Shoulder", f"shoulder.{side_en.lower()}")
        add(f"{side_jp}腕", f"arm_{side_en}", f"{side_jp}腕", f"{side_up}UpperArm",
            f"Bip01 {side_up[0]} UpperArm", f"J_Bip_{side_en}_UpperArm",
            f"upper_arm.{side_en.lower()}")
        add(f"{side_jp}腕捩", f"arm twist_{side_en}", f"{side_jp}腕捩")
        add(f"{side_jp}ひじ", f"elbow_{side_en}", f"{side_jp}ひじ", f"{side_jp}肘",
            f"{side_up}LowerArm", f"Bip01 {side_up[0]} Forearm",
            f"J_Bip_{side_en}_LowerArm", f"forearm.{side_en.lower()}")
        add(f"{side_jp}手捩", f"wrist twist_{side_en}", f"{side_jp}手捩")
        add(f"{side_jp}手首", f"wrist_{side_en}", f"{side_jp}手首", f"{side_up}Hand",
            f"Bip01 {side_up[0]} Hand", f"J_Bip_{side_en}_Hand", f"hand.{side_en.lower()}")

        # --- legs
        add(f"{side_jp}足", f"leg_{side_en}", f"{side_jp}足", f"{side_up}UpperLeg",
            f"Bip01 {side_up[0]} Thigh", f"J_Bip_{side_en}_UpperLeg", f"thigh.{side_en.lower()}")
        add(f"{side_jp}ひざ", f"knee_{side_en}", f"{side_jp}ひざ", f"{side_jp}膝",
            f"{side_up}LowerLeg", f"Bip01 {side_up[0]} Calf",
            f"J_Bip_{side_en}_LowerLeg", f"shin.{side_en.lower()}")
        add(f"{side_jp}足首", f"ankle_{side_en}", f"{side_jp}足首", f"{side_up}Foot",
            f"Bip01 {side_up[0]} Foot", f"J_Bip_{side_en}_Foot", f"foot.{side_en.lower()}")
        add(f"{side_jp}つま先", f"toe_{side_en}", f"{side_jp}つま先", f"{side_up}Toes",
            f"Bip01 {side_up[0]} Toe0", f"J_Bip_{side_en}_ToeBase")
        add(f"{side_jp}足ＩＫ", f"leg IK_{side_en}", f"{side_jp}足ＩＫ", f"{side_jp}足IK",
            f"{side_up}FootIK")
        add(f"{side_jp}つま先ＩＫ", f"toe IK_{side_en}", f"{side_jp}つま先ＩＫ",
            f"{side_jp}つま先IK", f"{side_up}ToeIK")
        add(f"{side_jp}足D", f"leg_{side_en}_D", f"{side_jp}足D")
        add(f"{side_jp}ひざD", f"knee_{side_en}_D", f"{side_jp}ひざD")
        add(f"{side_jp}足首D", f"ankle_{side_en}_D", f"{side_jp}足首D")

        # --- fingers
        finger_en = {
            "親指": ("thumb", "Thumb"),
            "人指": ("fore", "Index"),
            "中指": ("middle", "Middle"),
            "薬指": ("third", "Ring"),
            "小指": ("little", "Little"),
        }
        for fjp, (mmd_en, vrm_en) in finger_en.items():
            segs = (0, 1, 2) if fjp == "親指" else (1, 2, 3)
            for seg in segs:
                canonical = f"{side_jp}{fjp}{seg}"
                vrm_seg = {0: "Proximal", 1: "Proximal", 2: "Intermediate", 3: "Distal"}[seg]
                add(
                    canonical,
                    f"{mmd_en}{seg}_{side_en}",
                    canonical,
                    f"J_Bip_{side_en}_{vrm_en}{seg if fjp == '親指' else seg}",
                    f"{side_up}Hand{vrm_en}{max(1, seg)}",
                    f"J_Bip_{side_en}_{vrm_en}_{vrm_seg}",
                )

    _add_mixamo_aliases(table)
    return table


def _add_mixamo_aliases(table: dict[str, str]) -> None:
    """Mixamo / Mixamo-derived FBX rigs.

    Kept in its own pass because Mixamo's naming actively collides with Unity's
    humanoid names on two bones and getting it wrong silently retargets an arm
    onto a leg:

    * Mixamo ``LeftArm`` is the **upper** arm (Unity calls that ``LeftUpperArm``).
    * Mixamo ``LeftLeg`` is the **lower** leg / knee (Unity's ``LeftLowerLeg``),
      while the thigh is ``LeftUpLeg``.

    The ``mixamorig:`` / ``mixamorig1:`` prefixes are stripped by
    :func:`normalize_bone_name` before lookup, so only the bare names are listed.
    """

    spine = {
        "hips": "下半身",
        "spine": "上半身",
        "spine1": "上半身2",
        "spine2": "上半身2",
        "neck": "首",
        "head": "頭",
        "headtop_end": "頭",
    }
    for alias, canonical in spine.items():
        table.setdefault(alias, canonical)

    for side_jp, side_up in (("左", "Left"), ("右", "Right")):
        pairs = {
            f"{side_up}Shoulder": f"{side_jp}肩",
            f"{side_up}Arm": f"{side_jp}腕",
            f"{side_up}ForeArm": f"{side_jp}ひじ",
            f"{side_up}Hand": f"{side_jp}手首",
            f"{side_up}UpLeg": f"{side_jp}足",
            f"{side_up}Leg": f"{side_jp}ひざ",
            f"{side_up}Foot": f"{side_jp}足首",
            f"{side_up}ToeBase": f"{side_jp}つま先",
            f"{side_up}Eye": f"{side_jp}目",
        }
        for alias, canonical in pairs.items():
            table.setdefault(alias.lower(), canonical)

        finger_map = {
            "Thumb": "親指",
            "Index": "人指",
            "Middle": "中指",
            "Ring": "薬指",
            "Pinky": "小指",
        }
        for en, jp in finger_map.items():
            segs = (1, 2, 3) if jp != "親指" else (1, 2, 3)
            for seg in segs:
                canonical_seg = seg - 1 if jp == "親指" else seg
                canonical = f"{side_jp}{jp}{canonical_seg}"
                if canonical in CANONICAL_TO_KEY:
                    table.setdefault(f"{side_up.lower()}hand{en.lower()}{seg}", canonical)


BONE_ALIASES: dict[str, str] = _aliases()

# Prefixes some exporters bolt onto every bone name. Stripped before lookup so
# ``mixamorig:LeftArm`` and ``LeftArm`` resolve identically.
STRIPPABLE_PREFIXES: tuple[str, ...] = (
    "mixamorig1:",
    "mixamorig:",
    "mixamorig1_",
    "mixamorig_",
    "armature|",
    "root|",
)


def normalize_bone_name(name: str) -> str | None:
    """Map any known alias to the canonical Japanese MMD bone name.

    Returns ``None`` when the name is not recognised -- callers should then
    fall back to geometric matching.
    """
    if not name:
        return None
    key = name.strip()
    if key in CANONICAL_TO_KEY:
        return key

    lowered = key.lower()
    hit = BONE_ALIASES.get(lowered)
    if hit:
        return hit

    # Strip exporter prefixes (mixamorig:, Armature|, ...) and retry.
    for prefix in STRIPPABLE_PREFIXES:
        if lowered.startswith(prefix):
            stripped = lowered[len(prefix):]
            if stripped in CANONICAL_TO_KEY:
                return stripped
            hit = BONE_ALIASES.get(stripped)
            if hit:
                return hit
            lowered = stripped
            break

    # Last resort: normalise separators. "Left_Upper_Arm" / "left-upper-arm"
    # / "Left Upper Arm" all collapse onto the same key.
    collapsed = lowered.replace("_", "").replace("-", "").replace(" ", "")
    for alias, canonical in BONE_ALIASES.items():
        if alias.replace("_", "").replace("-", "").replace(" ", "").replace(".", "") == collapsed:
            return canonical
    return None


def is_standard_bone(name: str) -> bool:
    return name in CANONICAL_TO_KEY


# ---------------------------------------------------------------------------
# Morphs
# ---------------------------------------------------------------------------

#: Vowel mouth morphs used by lip-sync.
VOWEL_MORPHS: dict[str, str] = {"a": "あ", "i": "い", "u": "う", "e": "え", "o": "お"}

#: Morph groups that must not sum above 1.0 (exclusive control).
EXCLUSIVE_MORPH_GROUPS: dict[str, list[str]] = {
    "mouth_vowel": ["あ", "い", "う", "え", "お"],
    "mouth_shape": ["にやり", "にっこり", "∧", "▲", "口角上げ", "口角下げ", "口横広げ"],
    "eye_close": ["まばたき", "笑い", "ウィンク", "ウィンク右", "ウィンク２", "ｳｨﾝｸ２右",
                  "はぅ", "なごみ", "びっくり", "じと目", "なぬ！"],
    "brow": ["困る", "にこり", "怒り", "上", "下", "真面目", "眉頭左", "眉頭右"],
}

#: Emotion -> weighted morph recipe. Weights are pre-normalised to 0..1.
EMOTION_MORPHS: dict[str, dict[str, float]] = {
    "neutral": {},
    "joy": {"笑い": 0.85, "にこり": 0.7, "にっこり": 0.6},
    "happy": {"笑い": 0.6, "にこり": 0.55, "にやり": 0.4},
    "sad": {"困る": 0.8, "じと目": 0.35, "下": 0.5},
    "anger": {"怒り": 0.9, "真面目": 0.4, "∧": 0.5},
    "surprise": {"びっくり": 0.9, "上": 0.6, "お": 0.5},
    "fear": {"困る": 0.7, "びっくり": 0.5, "じと目": 0.3},
    "shy": {"照れ": 0.8, "はぅ": 0.5, "困る": 0.4},
    "smug": {"にやり": 0.8, "じと目": 0.5},
    "sleepy": {"なごみ": 0.7, "下": 0.4},
    "serious": {"真面目": 0.8, "怒り": 0.2},
}

#: Fallback aliases for common English morph naming.
MORPH_ALIASES: dict[str, str] = {
    "blink": "まばたき",
    "smile": "笑い",
    "wink": "ウィンク",
    "wink_r": "ウィンク右",
    "angry": "怒り",
    "sad": "困る",
    "surprise": "びっくり",
    "serious": "真面目",
    "blush": "照れ",
    "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お",
}


def normalize_morph_name(name: str) -> str:
    return MORPH_ALIASES.get(name.strip().lower(), name.strip())


def morph_group_of(morph: str) -> str | None:
    for group, members in EXCLUSIVE_MORPH_GROUPS.items():
        if morph in members:
            return group
    return None


# ---------------------------------------------------------------------------
# Mirroring
# ---------------------------------------------------------------------------

def mirror_bone_name(name: str) -> str:
    """Swap 左/右 (and Left/Right, _L/_R) in a bone name."""
    if name.startswith("左"):
        return "右" + name[1:]
    if name.startswith("右"):
        return "左" + name[1:]
    lowered = name.lower()
    if "left" in lowered:
        return _replace_ci(name, "left", "Right")
    if "right" in lowered:
        return _replace_ci(name, "right", "Left")
    if name.endswith("_L"):
        return name[:-2] + "_R"
    if name.endswith("_R"):
        return name[:-2] + "_L"
    if name.endswith(".L"):
        return name[:-2] + ".R"
    if name.endswith(".R"):
        return name[:-2] + ".L"
    return name


def _replace_ci(text: str, old: str, new: str) -> str:
    idx = text.lower().find(old.lower())
    if idx < 0:
        return text
    return text[:idx] + new + text[idx + len(old) :]


# ---------------------------------------------------------------------------
# Body-part groups (for bone-filtered blending)
# ---------------------------------------------------------------------------

BODY_GROUPS: dict[str, list[str]] = {
    "root": ["全ての親", "センター", "グルーブ"],
    "upper_body": ["上半身", "上半身2", "首", "頭", "左肩", "右肩", "左腕", "右腕",
                   "左ひじ", "右ひじ", "左手首", "右手首"],
    "lower_body": ["下半身", "腰", "左足", "右足", "左ひざ", "右ひざ", "左足首", "右足首",
                   "左つま先", "右つま先", "左足ＩＫ", "右足ＩＫ", "左つま先ＩＫ", "右つま先ＩＫ"],
    "head": ["首", "頭", "両目", "左目", "右目"],
    "arms": ["左肩", "右肩", "左腕", "右腕", "左ひじ", "右ひじ", "左手首", "右手首"],
    "arm_l": ["左肩", "左腕", "左ひじ", "左手首"],
    "arm_r": ["右肩", "右腕", "右ひじ", "右手首"],
    "legs": ["左足", "右足", "左ひざ", "右ひざ", "左足首", "右足首",
             "左足ＩＫ", "右足ＩＫ", "左つま先ＩＫ", "右つま先ＩＫ"],
    "fingers": [n for n in STANDARD_BONES.values() if any(f in n for f in _FINGER_JP.values())],
    "ik": ["左足ＩＫ", "右足ＩＫ", "左つま先ＩＫ", "右つま先ＩＫ"],
}


def resolve_bone_group(group: str) -> list[str]:
    key = group.strip().lower()
    if key not in BODY_GROUPS:
        raise KeyError(f"Unknown bone group '{group}'. Available: {sorted(BODY_GROUPS)}")
    return list(BODY_GROUPS[key])
