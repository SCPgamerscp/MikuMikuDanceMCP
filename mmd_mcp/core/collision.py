"""Interpenetration detection and correction *proposals*.

MMD's own Bullet physics stays authoritative -- this module never silently
overrides it. It detects the classic failures (hand through torso, foot below
the floor, knee hyperextension, limbs clipping the head) and produces a
:class:`CorrectionPlan` that the tool layer must show to the user for approval
before anything is applied. That is the "ユーザー承認補正" rule from the spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from . import math_3d as m3
from .math_3d import Vec3


@dataclass(slots=True)
class Capsule:
    """A line-segment + radius volume -- the right primitive for limbs."""

    name: str
    start: Vec3
    end: Vec3
    radius: float

    def closest_point_to(self, point: Vec3) -> Vec3:
        seg = m3.vec_sub(self.end, self.start)
        length_sq = m3.vec_dot(seg, seg)
        if length_sq < 1e-9:
            return self.start
        t = m3.clamp(m3.vec_dot(m3.vec_sub(point, self.start), seg) / length_sq, 0.0, 1.0)
        return m3.vec_add(self.start, m3.vec_scale(seg, t))

    def distance_to_point(self, point: Vec3) -> float:
        return m3.vec_distance(self.closest_point_to(point), point) - self.radius


@dataclass(slots=True)
class Sphere:
    name: str
    center: Vec3
    radius: float


@dataclass(slots=True)
class BoundingBox:
    min: Vec3
    max: Vec3

    @property
    def center(self) -> Vec3:
        return tuple((self.min[i] + self.max[i]) * 0.5 for i in range(3))  # type: ignore[return-value]

    @property
    def size(self) -> Vec3:
        return tuple(self.max[i] - self.min[i] for i in range(3))  # type: ignore[return-value]

    def contains(self, point: Vec3) -> bool:
        return all(self.min[i] <= point[i] <= self.max[i] for i in range(3))

    def intersects(self, other: "BoundingBox") -> bool:
        return all(
            self.min[i] <= other.max[i] and self.max[i] >= other.min[i] for i in range(3)
        )

    def expand(self, margin: float) -> "BoundingBox":
        return BoundingBox(
            min=tuple(c - margin for c in self.min),  # type: ignore[arg-type]
            max=tuple(c + margin for c in self.max),  # type: ignore[arg-type]
        )


def bounding_box(points: Iterable[Vec3]) -> BoundingBox:
    pts = list(points)
    if not pts:
        return BoundingBox((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return BoundingBox(
        min=tuple(min(p[i] for p in pts) for i in range(3)),  # type: ignore[arg-type]
        max=tuple(max(p[i] for p in pts) for i in range(3)),  # type: ignore[arg-type]
    )


def capsule_distance(a: Capsule, b: Capsule) -> float:
    """Signed distance between two capsules (negative == overlapping)."""
    p1, p2 = _closest_segment_points(a.start, a.end, b.start, b.end)
    return m3.vec_distance(p1, p2) - (a.radius + b.radius)


def _closest_segment_points(
    p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3
) -> tuple[Vec3, Vec3]:
    """Closest pair of points between segments p1q1 and p2q2 (Ericson)."""
    d1 = m3.vec_sub(q1, p1)
    d2 = m3.vec_sub(q2, p2)
    r = m3.vec_sub(p1, p2)
    a = m3.vec_dot(d1, d1)
    e = m3.vec_dot(d2, d2)
    f = m3.vec_dot(d2, r)

    if a <= 1e-9 and e <= 1e-9:
        return p1, p2
    if a <= 1e-9:
        s, t = 0.0, m3.clamp(f / e, 0.0, 1.0)
    else:
        c = m3.vec_dot(d1, r)
        if e <= 1e-9:
            t, s = 0.0, m3.clamp(-c / a, 0.0, 1.0)
        else:
            b = m3.vec_dot(d1, d2)
            denom = a * e - b * b
            s = m3.clamp((b * f - c * e) / denom, 0.0, 1.0) if denom > 1e-9 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, m3.clamp(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t, s = 1.0, m3.clamp((b - c) / a, 0.0, 1.0)

    return (
        m3.vec_add(p1, m3.vec_scale(d1, s)),
        m3.vec_add(p2, m3.vec_scale(d2, t)),
    )


# ---------------------------------------------------------------------------
# Body model
# ---------------------------------------------------------------------------

#: Limb segments as ``(label, start_bone, end_bone, radius)``.
BODY_SEGMENTS: list[tuple[str, str, str, float]] = [
    ("torso", "下半身", "首", 0.95),
    ("head", "首", "頭", 0.75),
    ("upper_arm_l", "左腕", "左ひじ", 0.35),
    ("lower_arm_l", "左ひじ", "左手首", 0.30),
    ("upper_arm_r", "右腕", "右ひじ", 0.35),
    ("lower_arm_r", "右ひじ", "右手首", 0.30),
    ("thigh_l", "左足", "左ひざ", 0.50),
    ("shin_l", "左ひざ", "左足首", 0.42),
    ("thigh_r", "右足", "右ひざ", 0.50),
    ("shin_r", "右ひざ", "右足首", 0.42),
]

#: Pairs that legitimately touch and should not be reported.
IGNORED_PAIRS: set[frozenset[str]] = {
    frozenset({"torso", "head"}),
    frozenset({"torso", "upper_arm_l"}),
    frozenset({"torso", "upper_arm_r"}),
    frozenset({"torso", "thigh_l"}),
    frozenset({"torso", "thigh_r"}),
    frozenset({"upper_arm_l", "lower_arm_l"}),
    frozenset({"upper_arm_r", "lower_arm_r"}),
    frozenset({"thigh_l", "shin_l"}),
    frozenset({"thigh_r", "shin_r"}),
    frozenset({"thigh_l", "thigh_r"}),
    frozenset({"head", "upper_arm_l"}),
    frozenset({"head", "upper_arm_r"}),
}


def build_body_capsules(bone_positions: dict[str, Vec3]) -> list[Capsule]:
    """Approximate a posed skeleton with capsules."""
    capsules: list[Capsule] = []
    for label, start_bone, end_bone, radius in BODY_SEGMENTS:
        start = bone_positions.get(start_bone)
        end = bone_positions.get(end_bone)
        if start is None or end is None:
            continue
        capsules.append(Capsule(name=label, start=m3.vec3(start), end=m3.vec3(end), radius=radius))
    return capsules


# ---------------------------------------------------------------------------
# Issues + correction plan
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CollisionIssue:
    """One detected problem at one frame."""

    frame: int
    kind: str                # penetration | floor | hyperextension | out_of_view
    severity: str            # info | warning | error
    parts: tuple[str, ...]
    depth: float             # how far into the violation, in MMD units
    message: str

    def to_dict(self) -> dict:
        return {
            "frame": self.frame,
            "kind": self.kind,
            "severity": self.severity,
            "parts": list(self.parts),
            "depth": round(self.depth, 4),
            "message": self.message,
        }


@dataclass(slots=True)
class Correction:
    """A proposed, *not yet applied* fix."""

    frame: int
    bone: str
    kind: str                       # translate | rotate
    delta_position: Vec3 = (0.0, 0.0, 0.0)
    delta_euler: Vec3 = (0.0, 0.0, 0.0)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "frame": self.frame,
            "bone": self.bone,
            "kind": self.kind,
            "delta_position": [round(c, 4) for c in self.delta_position],
            "delta_euler_deg": [round(c, 3) for c in self.delta_euler],
            "reason": self.reason,
        }


@dataclass(slots=True)
class CorrectionPlan:
    """Detected issues plus the fixes we would make -- pending user approval."""

    issues: list[CollisionIssue] = field(default_factory=list)
    corrections: list[Correction] = field(default_factory=list)
    frames_checked: int = 0

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def is_clean(self) -> bool:
        return not self.issues

    def human_summary(self) -> str:
        if self.is_clean:
            return f"No interpenetration found across {self.frames_checked} sampled frame(s)."
        kinds: dict[str, int] = {}
        for issue in self.issues:
            kinds[issue.kind] = kinds.get(issue.kind, 0) + 1
        parts = ", ".join(f"{k}: {v}" for k, v in sorted(kinds.items()))
        worst = max(self.issues, key=lambda i: i.depth)
        return (
            f"Found {len(self.issues)} issue(s) across {self.frames_checked} sampled "
            f"frame(s) ({parts}). Worst: {worst.message} at frame {worst.frame}. "
            f"{len(self.corrections)} correction(s) proposed -- these are NOT applied "
            f"until you approve them."
        )

    def to_dict(self) -> dict:
        return {
            "frames_checked": self.frames_checked,
            "issue_count": len(self.issues),
            "error_count": self.error_count,
            "is_clean": self.is_clean,
            "issues": [i.to_dict() for i in self.issues[:200]],
            "corrections": [c.to_dict() for c in self.corrections[:200]],
            "summary": self.human_summary(),
            "applied": False,
            "note": "Corrections require explicit user approval before being applied.",
        }


def detect_self_penetration(
    bone_positions: dict[str, Vec3],
    frame: int = 0,
    *,
    tolerance: float = -0.02,
) -> list[CollisionIssue]:
    """Capsule-vs-capsule check over one posed frame."""
    capsules = build_body_capsules(bone_positions)
    issues: list[CollisionIssue] = []

    for i in range(len(capsules)):
        for j in range(i + 1, len(capsules)):
            a, b = capsules[i], capsules[j]
            if frozenset({a.name, b.name}) in IGNORED_PAIRS:
                continue
            dist = capsule_distance(a, b)
            if dist < tolerance:
                depth = abs(dist)
                issues.append(
                    CollisionIssue(
                        frame=frame,
                        kind="penetration",
                        severity="error" if depth > 0.15 else "warning",
                        parts=(a.name, b.name),
                        depth=depth,
                        message=f"{a.name} intersects {b.name} by {depth:.3f} units",
                    )
                )
    return issues


def detect_floor_penetration(
    bone_positions: dict[str, Vec3],
    frame: int = 0,
    *,
    ground_y: float = 0.0,
    tolerance: float = 0.05,
    check_bones: Sequence[str] = ("左足首", "右足首", "左つま先", "右つま先",
                                  "左手首", "右手首", "センター"),
) -> list[CollisionIssue]:
    """Anything dipping below the floor plane."""
    issues: list[CollisionIssue] = []
    for bone in check_bones:
        pos = bone_positions.get(bone)
        if pos is None:
            continue
        depth = ground_y - pos[1]
        if depth > tolerance:
            issues.append(
                CollisionIssue(
                    frame=frame,
                    kind="floor",
                    severity="error" if depth > 0.3 else "warning",
                    parts=(bone,),
                    depth=depth,
                    message=f"{bone} is {depth:.3f} units below the floor",
                )
            )
    return issues


def detect_hyperextension(
    bone_positions: dict[str, Vec3],
    frame: int = 0,
    *,
    max_angle_deg: float = 178.0,
) -> list[CollisionIssue]:
    """Knees/elbows bent past straight (the classic 'broken leg' artifact)."""
    joints = [
        ("left knee", "左足", "左ひざ", "左足首"),
        ("right knee", "右足", "右ひざ", "右足首"),
        ("left elbow", "左腕", "左ひじ", "左手首"),
        ("right elbow", "右腕", "右ひじ", "右手首"),
    ]
    issues: list[CollisionIssue] = []
    for label, a_name, b_name, c_name in joints:
        a = bone_positions.get(a_name)
        b = bone_positions.get(b_name)
        c = bone_positions.get(c_name)
        if a is None or b is None or c is None:
            continue
        v1 = m3.vec_normalize(m3.vec_sub(a, b))
        v2 = m3.vec_normalize(m3.vec_sub(c, b))
        if m3.vec_length(v1) < 1e-6 or m3.vec_length(v2) < 1e-6:
            continue
        import math

        angle = math.degrees(math.acos(m3.clamp(m3.vec_dot(v1, v2), -1.0, 1.0)))
        if angle > max_angle_deg:
            issues.append(
                CollisionIssue(
                    frame=frame,
                    kind="hyperextension",
                    severity="warning",
                    parts=(label,),
                    depth=angle - max_angle_deg,
                    message=f"{label} is at {angle:.1f}deg (locked straight / inverted)",
                )
            )
    return issues


def analyze_frame(
    bone_positions: dict[str, Vec3],
    frame: int = 0,
    *,
    ground_y: float = 0.0,
) -> list[CollisionIssue]:
    return (
        detect_self_penetration(bone_positions, frame)
        + detect_floor_penetration(bone_positions, frame, ground_y=ground_y)
        + detect_hyperextension(bone_positions, frame)
    )


def propose_corrections(issues: Sequence[CollisionIssue]) -> list[Correction]:
    """Turn issues into concrete, minimal, reversible fixes."""
    corrections: list[Correction] = []
    for issue in issues:
        if issue.kind == "floor":
            bone = issue.parts[0]
            lift_bone = {
                "左足首": "左足ＩＫ", "右足首": "右足ＩＫ",
                "左つま先": "左つま先ＩＫ", "右つま先": "右つま先ＩＫ",
            }.get(bone, bone)
            corrections.append(
                Correction(
                    frame=issue.frame,
                    bone=lift_bone,
                    kind="translate",
                    delta_position=(0.0, issue.depth + 0.02, 0.0),
                    reason=f"Lift {bone} out of the floor ({issue.depth:.3f} units below).",
                )
            )
        elif issue.kind == "penetration":
            part = next(
                (p for p in issue.parts if p.startswith(("lower_arm", "upper_arm"))), None
            )
            if part is None:
                continue
            side = "左" if part.endswith("_l") else "右"
            bone = f"{side}腕"
            sign = 1.0 if side == "左" else -1.0
            magnitude = min(20.0, max(3.0, issue.depth * 60.0))
            corrections.append(
                Correction(
                    frame=issue.frame,
                    bone=bone,
                    kind="rotate",
                    delta_euler=(0.0, 0.0, sign * magnitude),
                    reason=(
                        f"Rotate {bone} outward by {magnitude:.1f}deg to clear "
                        f"{' / '.join(issue.parts)} ({issue.depth:.3f} units of overlap)."
                    ),
                )
            )
        elif issue.kind == "hyperextension":
            label = issue.parts[0]
            bone = {
                "left knee": "左ひざ", "right knee": "右ひざ",
                "left elbow": "左ひじ", "right elbow": "右ひじ",
            }.get(label)
            if bone is None:
                continue
            corrections.append(
                Correction(
                    frame=issue.frame,
                    bone=bone,
                    kind="rotate",
                    delta_euler=(-min(8.0, issue.depth + 3.0), 0.0, 0.0),
                    reason=f"Add a slight natural bend to {bone} to break the lock.",
                )
            )
    return corrections


def build_correction_plan(
    frames: dict[int, dict[str, Vec3]],
    *,
    ground_y: float = 0.0,
) -> CorrectionPlan:
    """Analyse a set of sampled frames and propose fixes for all of them."""
    plan = CorrectionPlan(frames_checked=len(frames))
    for frame, positions in sorted(frames.items()):
        plan.issues.extend(analyze_frame(positions, frame, ground_y=ground_y))
    plan.corrections = propose_corrections(plan.issues)
    return plan
