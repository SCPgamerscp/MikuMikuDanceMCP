"""Motion retargeting between models of different proportions.

Three problems have to be solved to reuse one model's .vmd on another:

1. **Name mismatch** -- the source rig may not use standard MMD bone names.
   Solved by :func:`build_bone_mapping` (alias table first, then geometry).
2. **Scale mismatch** -- a 158 cm model's centre/IK translations sink a 130 cm
   loli model into the floor. Solved by per-axis scale factors derived from
   measured limb lengths (:func:`compute_scale_profile`).
3. **Rest-pose mismatch** -- an A-pose source vs T-pose target needs a rotation
   offset baked into every arm key (:func:`compute_rest_offsets`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from ..parsers.pmx_parser import PmxModel
from ..parsers.vmd_parser import BoneFrame, VmdMotion
from . import math_3d as m3
from .bone_names import CANONICAL_TO_KEY, STANDARD_BONES, normalize_bone_name
from .math_3d import Quat, Vec3


@dataclass(slots=True)
class BoneMapping:
    """Source bone name -> target bone name, with provenance."""

    mapping: dict[str, str] = field(default_factory=dict)
    unmapped: list[str] = field(default_factory=list)
    method: dict[str, str] = field(default_factory=dict)  # bone -> alias|geometry|exact

    def to_dict(self) -> dict:
        return {
            "mapped_count": len(self.mapping),
            "unmapped_count": len(self.unmapped),
            "mapping": self.mapping,
            "unmapped": self.unmapped,
            "method_counts": {
                m: sum(1 for v in self.method.values() if v == m)
                for m in set(self.method.values())
            },
        }


@dataclass(slots=True)
class ScaleProfile:
    """Per-axis and per-limb scale factors from source model to target model."""

    uniform: float = 1.0
    height_ratio: float = 1.0
    leg_ratio: float = 1.0
    arm_ratio: float = 1.0
    torso_ratio: float = 1.0
    shoulder_ratio: float = 1.0

    def factor_for_bone(self, bone: str) -> float:
        """Pick the most anatomically appropriate ratio for *bone*."""
        key = CANONICAL_TO_KEY.get(bone, "")
        if "leg_ik" in key or "toe_ik" in key or key.startswith(("leg", "knee", "ankle", "toe")):
            return self.leg_ratio
        if key.startswith(("arm", "elbow", "wrist")) or "finger" in key:
            return self.arm_ratio
        if key in {"center", "groove", "root", "waist", "lower_body", "upper_body", "upper_body2"}:
            return self.torso_ratio
        if key.startswith("shoulder"):
            return self.shoulder_ratio
        return self.uniform

    def to_dict(self) -> dict:
        return {
            "uniform": round(self.uniform, 5),
            "height_ratio": round(self.height_ratio, 5),
            "leg_ratio": round(self.leg_ratio, 5),
            "arm_ratio": round(self.arm_ratio, 5),
            "torso_ratio": round(self.torso_ratio, 5),
            "shoulder_ratio": round(self.shoulder_ratio, 5),
        }


# ---------------------------------------------------------------------------
# Bone mapping
# ---------------------------------------------------------------------------

def build_bone_mapping(
    source_bones: Sequence[str],
    target: PmxModel | Sequence[str],
    *,
    source_model: PmxModel | None = None,
    use_geometry: bool = True,
) -> BoneMapping:
    """Map *source_bones* onto the target rig's bone names.

    Strategy, in order of confidence:
      1. exact name match,
      2. alias-table normalisation on both sides,
      3. geometric matching (requires both PMX models).
    """
    target_model = target if isinstance(target, PmxModel) else None
    target_names = (
        target_model.bone_names() if target_model is not None else list(target)  # type: ignore[arg-type]
    )
    target_set = set(target_names)
    # canonical target name -> actual target name
    target_canonical: dict[str, str] = {}
    for name in target_names:
        canonical = normalize_bone_name(name)
        if canonical and canonical not in target_canonical:
            target_canonical[canonical] = name

    result = BoneMapping()
    for src in source_bones:
        # 1. exact
        if src in target_set:
            result.mapping[src] = src
            result.method[src] = "exact"
            continue
        # 2. alias
        canonical = normalize_bone_name(src)
        if canonical and canonical in target_canonical:
            result.mapping[src] = target_canonical[canonical]
            result.method[src] = "alias"
            continue
        if canonical and canonical in target_set:
            result.mapping[src] = canonical
            result.method[src] = "alias"
            continue
        result.unmapped.append(src)

    # 3. geometry, for whatever is still unmapped
    if use_geometry and source_model is not None and target_model is not None and result.unmapped:
        geometric = match_bones_geometrically(source_model, target_model, result.unmapped)
        for src, dst in geometric.items():
            result.mapping[src] = dst
            result.method[src] = "geometry"
        result.unmapped = [b for b in result.unmapped if b not in geometric]

    return result


def match_bones_geometrically(
    source: PmxModel,
    target: PmxModel,
    candidates: Sequence[str],
    *,
    tolerance: float = 0.15,
) -> dict[str, str]:
    """Match leftover bones by normalized skeleton position.

    Both skeletons are normalized to unit height and centred on their root, so
    "the bone 82 % up the body, 12 % to the left" matches across proportions.
    """
    src_h = source.height_estimate() or 1.0
    tgt_h = target.height_estimate() or 1.0
    if src_h <= 0 or tgt_h <= 0:
        return {}

    def normalized(model: PmxModel, height: float) -> dict[str, Vec3]:
        ys = [b.position[1] for b in model.bones] or [0.0]
        min_y = min(ys)
        return {
            b.name: (
                b.position[0] / height,
                (b.position[1] - min_y) / height,
                b.position[2] / height,
            )
            for b in model.bones
        }

    src_norm = normalized(source, src_h)
    tgt_norm = normalized(target, tgt_h)
    already_used: set[str] = set()

    out: dict[str, str] = {}
    for name in candidates:
        sp = src_norm.get(name)
        if sp is None:
            continue
        best, best_dist = None, tolerance
        for tname, tp in tgt_norm.items():
            if tname in already_used:
                continue
            # Enforce side consistency -- never map a left bone to a right one.
            if (sp[0] > 0.02) != (tp[0] > 0.02) and abs(sp[0]) > 0.02:
                continue
            d = m3.vec_distance(sp, tp)
            if d < best_dist:
                best, best_dist = tname, d
        if best is not None:
            out[name] = best
            already_used.add(best)
    return out


def suggest_bone_renames(model: PmxModel) -> dict[str, str]:
    """Propose ``current_name -> standard_japanese_name`` renames for a rig.

    Returned as a *suggestion* only -- actually editing a .pmx is a
    user-approved operation handled by the tool layer.
    """
    suggestions: dict[str, str] = {}
    existing = set(model.bone_names())
    for bone in model.bones:
        if bone.name in CANONICAL_TO_KEY:
            continue  # already standard
        canonical = normalize_bone_name(bone.name)
        if canonical and canonical not in existing:
            suggestions[bone.name] = canonical
    return suggestions


def missing_standard_bones(model: PmxModel, *, essential_only: bool = True) -> list[str]:
    """Standard bones the model lacks (motions targeting them will no-op)."""
    essential = [
        "センター", "上半身", "下半身", "首", "頭",
        "左腕", "右腕", "左ひじ", "右ひじ", "左手首", "右手首",
        "左足", "右足", "左ひざ", "右ひざ", "左足首", "右足首",
        "左足ＩＫ", "右足ＩＫ",
    ]
    wanted = essential if essential_only else list(STANDARD_BONES.values())
    have = set(model.bone_names())
    have_canonical = {normalize_bone_name(n) or n for n in have}
    return [b for b in wanted if b not in have and b not in have_canonical]


# ---------------------------------------------------------------------------
# Scale
# ---------------------------------------------------------------------------

def _safe_ratio(target_len: float | None, source_len: float | None, default: float = 1.0) -> float:
    if not target_len or not source_len or source_len < 1e-6:
        return default
    return target_len / source_len


def compute_scale_profile(source: PmxModel, target: PmxModel) -> ScaleProfile:
    """Measure how the target's proportions differ from the source's."""
    src_h = source.height_estimate()
    tgt_h = target.height_estimate()
    height_ratio = _safe_ratio(tgt_h, src_h)

    leg = _safe_ratio(
        _limb_length(target, ["右足", "右ひざ", "右足首"]),
        _limb_length(source, ["右足", "右ひざ", "右足首"]),
        height_ratio,
    )
    arm = _safe_ratio(
        _limb_length(target, ["右腕", "右ひじ", "右手首"]),
        _limb_length(source, ["右腕", "右ひじ", "右手首"]),
        height_ratio,
    )
    torso = _safe_ratio(
        _limb_length(target, ["下半身", "上半身", "首"]),
        _limb_length(source, ["下半身", "上半身", "首"]),
        height_ratio,
    )
    shoulder = _safe_ratio(
        target.bone_length("左肩", "右肩"), source.bone_length("左肩", "右肩"), height_ratio
    )

    return ScaleProfile(
        uniform=height_ratio,
        height_ratio=height_ratio,
        leg_ratio=leg,
        arm_ratio=arm,
        torso_ratio=torso,
        shoulder_ratio=shoulder,
    )


def _limb_length(model: PmxModel, chain: Sequence[str]) -> float | None:
    total = 0.0
    found = False
    for a, b in zip(chain, chain[1:]):
        seg = model.bone_length(a, b)
        if seg is None:
            return None
        total += seg
        found = True
    return total if found else None


# ---------------------------------------------------------------------------
# Rest pose offsets (A-pose vs T-pose)
# ---------------------------------------------------------------------------

def compute_rest_offsets(
    source: PmxModel,
    target: PmxModel,
    bones: Sequence[str] | None = None,
) -> dict[str, Quat]:
    """Rotation offsets that align the target's rest pose with the source's.

    For each bone we compare the direction to its child in both models and
    store the rotation between them. Applying this offset makes an A-pose
    source motion sit correctly on a T-pose target.
    """
    pairs = bones or ["左腕", "右腕", "左ひじ", "右ひじ", "左足", "右足", "左ひざ", "右ひざ"]
    offsets: dict[str, Quat] = {}

    for name in pairs:
        s_bone = source.bone_by_name(name)
        t_bone = target.bone_by_name(name)
        if s_bone is None or t_bone is None:
            continue
        s_dir = _rest_direction(source, name)
        t_dir = _rest_direction(target, name)
        if s_dir is None or t_dir is None:
            continue
        angle = m3.quat_angle_between(
            m3.quat_look_rotation(s_dir), m3.quat_look_rotation(t_dir)
        )
        if angle < 1.0:  # already aligned; don't add noise
            continue
        offsets[name] = _rotation_between(s_dir, t_dir)
    return offsets


def _rest_direction(model: PmxModel, name: str) -> Vec3 | None:
    bone = model.bone_by_name(name)
    if bone is None:
        return None
    children = model.children_of(bone)
    if children:
        child = children[0]
        d = m3.vec_sub(child.position, bone.position)
    elif bone.tail_bone_index >= 0 and bone.tail_bone_index < len(model.bones):
        d = m3.vec_sub(model.bones[bone.tail_bone_index].position, bone.position)
    else:
        d = bone.tail_offset
    return m3.vec_normalize(d) if m3.vec_length(d) > 1e-6 else None


def _rotation_between(a: Vec3, b: Vec3) -> Quat:
    u, v = m3.vec_normalize(a), m3.vec_normalize(b)
    dot = m3.clamp(m3.vec_dot(u, v), -1.0, 1.0)
    if dot > 0.999999:
        return m3.IDENTITY_QUAT
    if dot < -0.999999:
        fallback = (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0)
        return m3.quat_from_axis_angle(m3.vec_cross(u, fallback), 180.0)
    return m3.quat_from_axis_angle(m3.vec_cross(u, v), math.degrees(math.acos(dot)))


# ---------------------------------------------------------------------------
# The actual retarget
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class RetargetReport:
    mapping: BoneMapping
    scale: ScaleProfile
    rest_offsets: dict[str, Quat] = field(default_factory=dict)
    translated_frames: int = 0
    dropped_frames: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "mapping": self.mapping.to_dict(),
            "scale": self.scale.to_dict(),
            "rest_offset_bones": sorted(self.rest_offsets),
            "translated_frames": self.translated_frames,
            "dropped_frames": self.dropped_frames,
            "warnings": self.warnings,
        }


def retarget_motion(
    motion: VmdMotion,
    source_model: PmxModel | None,
    target_model: PmxModel,
    *,
    scale_translations: bool = True,
    apply_rest_offsets: bool = True,
    keep_unmapped: bool = False,
) -> tuple[VmdMotion, RetargetReport]:
    """Retarget *motion* onto *target_model*.

    When *source_model* is ``None`` we can still do name mapping (alias table)
    but scale correction falls back to 1.0, since there is nothing to measure.
    """
    mapping = build_bone_mapping(
        motion.bone_names,          # VmdMotion exposes this as a property
        target_model,
        source_model=source_model,
        use_geometry=source_model is not None,
    )

    if source_model is not None:
        scale = compute_scale_profile(source_model, target_model)
        rest_offsets = (
            compute_rest_offsets(source_model, target_model) if apply_rest_offsets else {}
        )
    else:
        scale = ScaleProfile()
        rest_offsets = {}

    out = VmdMotion(
        model_name=target_model.name or motion.model_name,
        morph_frames=list(motion.morph_frames),
        camera_frames=list(motion.camera_frames),
        light_frames=list(motion.light_frames),
        self_shadow_frames=list(motion.self_shadow_frames),
        show_ik_frames=list(motion.show_ik_frames),
    )

    report = RetargetReport(mapping=mapping, scale=scale, rest_offsets=rest_offsets)

    if source_model is None:
        # Silence here would be the worst outcome: the motion *looks* retargeted,
        # but a 1.4x-taller model gets the original centre translations and its
        # feet float or sink.  Say so, and say how to fix it.
        report.warnings.append(
            "ソースモデル(.pmx)が指定されていないため、スケール補正を行いませんでした"
            "（移動量は 1:1 のまま／回転のみ移植）。"
            "元モーションのモデルを source_model に渡すと自動スケーリングが有効になります。"
        )

    for frame in motion.bone_frames:
        target_name = mapping.mapping.get(frame.name)
        if target_name is None:
            if keep_unmapped:
                out.bone_frames.append(frame.copy())
            else:
                report.dropped_frames += 1
            continue

        position = frame.position
        if scale_translations and any(abs(c) > 1e-9 for c in position):
            factor = scale.factor_for_bone(target_name)
            position = m3.vec_scale(position, factor)

        rotation = frame.rotation
        offset = rest_offsets.get(target_name)
        if offset is not None:
            rotation = m3.quat_multiply(offset, rotation)

        out.bone_frames.append(
            frame.copy(name=target_name, position=position, rotation=rotation)
        )
        report.translated_frames += 1

    if mapping.unmapped:
        report.warnings.append(
            f"{len(mapping.unmapped)} source bone(s) had no counterpart on the target "
            f"and were dropped: {', '.join(mapping.unmapped[:8])}"
            + (" ..." if len(mapping.unmapped) > 8 else "")
        )
    missing = missing_standard_bones(target_model)
    if missing:
        report.warnings.append(
            f"Target model is missing standard bones: {', '.join(missing)}. "
            "Motion on those bones will have no visible effect."
        )

    return out.sort(), report


def mirror_motion(motion: VmdMotion) -> VmdMotion:
    """Produce a left/right mirrored copy of *motion*.

    Mirroring across the YZ plane means: negate X translation, and negate the
    Y and Z components of the rotation quaternion (which flips handedness),
    then swap left/right bone names.
    """
    from .bone_names import mirror_bone_name

    out = VmdMotion(
        model_name=motion.model_name,
        morph_frames=[m for m in motion.morph_frames],
        camera_frames=list(motion.camera_frames),
        light_frames=list(motion.light_frames),
        self_shadow_frames=list(motion.self_shadow_frames),
    )

    for f in motion.bone_frames:
        px, py, pz = f.position
        rx, ry, rz, rw = f.rotation
        out.bone_frames.append(
            BoneFrame(
                name=mirror_bone_name(f.name),
                frame=f.frame,
                position=(-px, py, pz),
                rotation=(rx, -ry, -rz, rw),
                interpolation=f.interpolation,
            )
        )

    for kf in motion.show_ik_frames:
        out.show_ik_frames.append(
            type(kf)(
                frame=kf.frame,
                visible=kf.visible,
                ik_states={mirror_bone_name(k): v for k, v in kf.ik_states.items()},
            )
        )

    return out.sort()
