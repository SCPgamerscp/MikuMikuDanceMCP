"""Multi-character scenes: formations, mutual gaze, hand-off sync, external parent.

Spec 4.3 (multi-character timeline) and the 外部親 half of spec 4.4.

MMD has no concept of a "scene" file that owns several characters plus their
relationships -- that lives only in the .pmm, which we deliberately do not
rewrite (see :mod:`mmd_mcp.parsers.pmm_parser`).  So a :class:`Scene` here is an
in-memory director's plan that emits **one VMD per character** plus an
:class:`ExternalParentPlan` describing the parenting/timeline switches the user
(or the GUI layer) applies in MMD's 外部親 panel.

The external-parent design deserves a note.  When character A hands a prop to
character B, MMD's correct answer is: the prop's 全ての親 is externally parented
to A's right hand until frame N, then to B's left hand from frame N on.  You
cannot express that inside a VMD -- it is project state.  What we *can* do is
compute exactly which bone, which frame, and which registration order, and hand
the user a checklist that is right the first time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from ..parsers.vmd_parser import BoneFrame, VmdMotion
from .bone_names import STANDARD_BONES
from .ik_solver import solve_gaze
from .math_3d import (
    Quat,
    Vec3,
    quat_from_euler,
    quat_to_euler,
    vec_add,
    vec_length,
    vec_sub,
)
from .motion_builder import make_bone_frame

__all__ = [
    "FORMATION_PRESETS",
    "Placement",
    "Character",
    "ExternalParentLink",
    "ExternalParentPlan",
    "HandoffSpec",
    "build_formation",
    "place_characters",
    "build_mutual_gaze",
    "build_group_gaze",
    "build_external_parent_plan",
    "build_handoff",
    "offset_motion_to_placement",
    "align_timelines",
    "describe_formations",
]


# ---------------------------------------------------------------------------
# Placement / formations
# ---------------------------------------------------------------------------
#
# MMD units: roughly 1 unit == 8 cm, a default Miku is ~20 units tall.
# Comfortable stage spacing between adjacent performers is 6-10 units.

DEFAULT_SPACING = 8.0

FORMATION_PRESETS: dict[str, str] = {
    "line": "evenly spaced along X, all facing the camera",
    "arc": "shallow arc bowing toward the camera; the classic idol-group look",
    "v": "V / delta wedge with a centre lead stepped forward",
    "wedge": "inverted V, lead at the back",
    "circle": "ring facing inward -- use for group dialogue, not for camera-facing shots",
    "diagonal": "staggered diagonal, gives depth in a single wide shot",
    "duo_facing": "two characters facing each other at conversational distance",
    "duo_side": "two characters side by side, both facing camera",
    "triangle": "three-point triangle, front-centre lead",
    "grid": "rows and columns, for backup dancers",
    "stack": "all at origin -- for solo work or deliberate overlap",
}


@dataclass(slots=True)
class Placement:
    """Where a character stands and which way they face.

    ``rotation_y_deg`` is a yaw in degrees; 0 faces +Z (toward the default
    camera in MMD's left-handed Y-up system).
    """

    position: Vec3 = (0.0, 0.0, 0.0)
    rotation_y_deg: float = 0.0
    label: str = ""

    def facing_vector(self) -> Vec3:
        rad = math.radians(self.rotation_y_deg)
        return (math.sin(rad), 0.0, math.cos(rad))

    def eye_position(self, *, eye_height: float = 16.0) -> Vec3:
        return (self.position[0], self.position[1] + eye_height, self.position[2])

    def to_dict(self) -> dict:
        return {
            "position": [round(v, 3) for v in self.position],
            "rotation_y_deg": round(self.rotation_y_deg, 2),
            "label": self.label,
        }


@dataclass(slots=True)
class Character:
    """One performer in the scene."""

    name: str
    model_path: str = ""
    placement: Placement = field(default_factory=Placement)
    motion: VmdMotion | None = None
    eye_height: float = 16.0
    start_frame: int = 0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "model_path": self.model_path,
            "placement": self.placement.to_dict(),
            "eye_height": self.eye_height,
            "start_frame": self.start_frame,
            "has_motion": self.motion is not None,
            "motion_frames": 0 if self.motion is None else len(self.motion.bone_frames),
        }


def build_formation(
    count: int,
    *,
    style: str = "arc",
    spacing: float = DEFAULT_SPACING,
    center: Vec3 = (0.0, 0.0, 0.0),
    face_camera: bool = True,
    depth: float = 4.0,
    columns: int = 3,
) -> list[Placement]:
    """Compute standing positions for ``count`` characters.

    Returned in **stage order left-to-right from the camera's point of view**,
    which is the order a director names people in, not the order MMD loads them.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    style = style.strip().lower().replace(" ", "_").replace("-", "_")
    if style not in FORMATION_PRESETS:
        raise KeyError(
            f"unknown formation {style!r}; available: {', '.join(sorted(FORMATION_PRESETS))}"
        )

    cx, cy, cz = center
    out: list[Placement] = []

    def add(x: float, z: float, yaw: float, label: str) -> None:
        out.append(Placement(position=(cx + x, cy, cz + z), rotation_y_deg=yaw, label=label))

    mid = (count - 1) / 2.0

    if style == "stack":
        for i in range(count):
            add(0.0, 0.0, 0.0, f"slot{i}")

    elif style in {"line", "duo_side"}:
        for i in range(count):
            add((i - mid) * spacing, 0.0, 0.0, f"slot{i}")

    elif style == "arc":
        # Chord = (count-1)*spacing, sagitta = depth.  Solve for the radius so
        # the arc keeps the requested neighbour spacing regardless of headcount.
        chord = max(spacing, (count - 1) * spacing)
        sag = max(0.5, depth)
        radius = (chord * chord / (8.0 * sag)) + (sag / 2.0)
        half_angle = math.asin(min(1.0, chord / (2.0 * radius)))
        for i in range(count):
            t = 0.0 if count == 1 else (i / (count - 1)) * 2.0 - 1.0
            ang = t * half_angle
            x = radius * math.sin(ang)
            z = radius * math.cos(ang) - radius + sag
            yaw = 0.0 if face_camera else math.degrees(-ang)
            add(x, z, yaw, f"slot{i}")

    elif style == "v":
        for i in range(count):
            off = abs(i - mid)
            add((i - mid) * spacing, off * depth, 0.0, f"slot{i}")

    elif style == "wedge":
        for i in range(count):
            off = abs(i - mid)
            add((i - mid) * spacing, -off * depth, 0.0, f"slot{i}")

    elif style == "circle":
        radius = max(spacing, spacing * count / (2.0 * math.pi)) * 1.2
        for i in range(count):
            ang = 2.0 * math.pi * i / count
            x = radius * math.sin(ang)
            z = radius * math.cos(ang)
            # Face inward: yaw points back at the centre.
            yaw = math.degrees(math.atan2(-x, -z))
            add(x, z, yaw, f"slot{i}")

    elif style == "diagonal":
        for i in range(count):
            add((i - mid) * spacing, (i - mid) * depth, 0.0, f"slot{i}")

    elif style == "duo_facing":
        half = spacing / 2.0
        add(0.0, -half, 0.0, "slot0")
        add(0.0, half, 180.0, "slot1")
        for i in range(2, count):
            add((i - 1) * spacing, 0.0, 90.0, f"slot{i}")

    elif style == "triangle":
        add(0.0, depth, 0.0, "slot0")
        for i in range(1, count):
            side = -1 if i % 2 else 1
            rank = (i + 1) // 2
            add(side * rank * spacing, 0.0, 0.0, f"slot{i}")

    elif style == "grid":
        cols = max(1, int(columns))
        for i in range(count):
            row, col = divmod(i, cols)
            row_mid = (cols - 1) / 2.0
            add((col - row_mid) * spacing, row * depth * -1.0, 0.0, f"slot{i}")

    return out[:count]


def place_characters(
    names: Sequence[str],
    *,
    style: str = "arc",
    spacing: float = DEFAULT_SPACING,
    center: Vec3 = (0.0, 0.0, 0.0),
    model_paths: Sequence[str] | None = None,
) -> list[Character]:
    """Build :class:`Character` objects for a named cast in a formation."""

    placements = build_formation(len(names), style=style, spacing=spacing, center=center)
    chars: list[Character] = []
    for i, name in enumerate(names):
        placement = placements[i]
        placement.label = name
        chars.append(
            Character(
                name=name,
                model_path=(model_paths[i] if model_paths and i < len(model_paths) else ""),
                placement=placement,
            )
        )
    return chars


# ---------------------------------------------------------------------------
# Motion offsetting
# ---------------------------------------------------------------------------


def offset_motion_to_placement(
    motion: VmdMotion,
    placement: Placement,
    *,
    root_bone: str | None = None,
    frame_offset: int = 0,
) -> VmdMotion:
    """Move a motion to a stage position by keying the root bone.

    Only the root ("全ての親", falling back to "センター") gets the world offset --
    baking the translation into every bone would fight the physics and break
    foot IK.  That is also why we rotate only the root: MMD then rotates the
    entire character coherently.
    """

    root = root_bone or STANDARD_BONES.get("root", "全ての親")
    out = VmdMotion(model_name=motion.model_name)

    has_root = any(f.name == root for f in motion.bone_frames)
    if not has_root:
        fallback = STANDARD_BONES.get("center", "センター")
        if any(f.name == fallback for f in motion.bone_frames):
            root = fallback

    yaw_q = quat_from_euler(0.0, placement.rotation_y_deg, 0.0)
    px, py, pz = placement.position

    for f in motion.bone_frames:
        nf = f.copy(frame=f.frame + frame_offset)
        if nf.name == root:
            nf.position = (
                nf.position[0] + px,
                nf.position[1] + py,
                nf.position[2] + pz,
            )
            if placement.rotation_y_deg:
                ex, ey, ez = quat_to_euler(nf.rotation)
                nf.rotation = quat_from_euler(ex, ey + placement.rotation_y_deg, ez)
        out.bone_frames.append(nf)

    # If the motion had no root track at all, add one so the offset still applies.
    if not any(f.name == root for f in out.bone_frames):
        out.bone_frames.append(
            make_bone_frame(
                STANDARD_BONES.get("root", "全ての親"),
                frame_offset,
                position=(px, py, pz),
                rotation=yaw_q,
            )
        )

    for m in motion.morph_frames:
        out.morph_frames.append(
            type(m)(name=m.name, frame=m.frame + frame_offset, weight=m.weight)
        )
    out.sort()
    return out


def align_timelines(
    characters: Sequence[Character],
    *,
    sync_points: dict[str, int] | None = None,
) -> dict:
    """Report / resolve per-character timeline offsets.

    ``sync_points`` maps character name -> the frame at which that character's
    *own* motion reaches the shared beat.  We shift everyone so those beats land
    together, which is how you make four separately-authored dances hit the
    chorus at the same time.
    """

    if not characters:
        return {"offsets": {}, "total_frames": 0, "notes": ["no characters"]}

    offsets: dict[str, int] = {}
    if sync_points:
        latest = max(sync_points.values())
        for c in characters:
            own = sync_points.get(c.name)
            offsets[c.name] = c.start_frame + (latest - own if own is not None else 0)
    else:
        for c in characters:
            offsets[c.name] = c.start_frame

    total = 0
    for c in characters:
        if c.motion is not None:
            total = max(total, c.motion.max_frame + offsets.get(c.name, 0))

    notes = []
    if sync_points:
        notes.append(
            "Offsets shift each character so their sync frames coincide; "
            f"the reference beat is frame {max(sync_points.values())}."
        )
    return {"offsets": offsets, "total_frames": total, "notes": notes}


# ---------------------------------------------------------------------------
# Gaze between characters
# ---------------------------------------------------------------------------


def build_mutual_gaze(
    a: Character,
    b: Character,
    start_frame: int,
    end_frame: int,
    *,
    mode: str = "mutual",
    break_frame: int | None = None,
    ease_frames: int = 6,
) -> dict[str, VmdMotion]:
    """Two characters looking at each other (or one looking away).

    ``mode``:
      * ``mutual``    -- both hold eye contact for the whole span
      * ``one_way``   -- *a* looks at *b*; *b* stays neutral
      * ``glance``    -- *a* glances at *b* and returns (チラ見)
      * ``avoid``     -- both start in contact, then *b* looks away at
                         ``break_frame`` (目を逸らす)

    Gaze is distributed 70% eyes / 20% head / 10% neck per the spec's golden
    ratio, which is what stops it looking like an owl turning its whole head.
    """

    mode = mode.strip().lower()
    out: dict[str, VmdMotion] = {
        a.name: VmdMotion(model_name=a.name),
        b.name: VmdMotion(model_name=b.name),
    }

    a_eye = a.placement.eye_position(eye_height=a.eye_height)
    b_eye = b.placement.eye_position(eye_height=b.eye_height)

    def gaze_frames(watcher: Character, target: Vec3, frame: int) -> list[BoneFrame]:
        eye = watcher.placement.eye_position(eye_height=watcher.eye_height)
        forward = watcher.placement.facing_vector()
        rotations = solve_gaze(eye, target, forward=forward)
        return [
            make_bone_frame(bone, frame, rotation=q, easing="ease_in_out")
            for bone, q in rotations.items()
        ]

    def neutral_frames(watcher: Character, frame: int) -> list[BoneFrame]:
        bones = ("両目", "頭", "首")
        return [make_bone_frame(bone, frame, easing="ease_in_out") for bone in bones]

    if mode == "mutual":
        for f in (start_frame, end_frame):
            out[a.name].bone_frames.extend(gaze_frames(a, b_eye, f))
            out[b.name].bone_frames.extend(gaze_frames(b, a_eye, f))

    elif mode == "one_way":
        for f in (start_frame, end_frame):
            out[a.name].bone_frames.extend(gaze_frames(a, b_eye, f))
        out[b.name].bone_frames.extend(neutral_frames(b, start_frame))

    elif mode == "glance":
        peak = start_frame + max(1, (end_frame - start_frame) // 3)
        hold = peak + max(2, ease_frames)
        out[a.name].bone_frames.extend(neutral_frames(a, start_frame))
        out[a.name].bone_frames.extend(gaze_frames(a, b_eye, peak))
        out[a.name].bone_frames.extend(gaze_frames(a, b_eye, hold))
        out[a.name].bone_frames.extend(neutral_frames(a, end_frame))

    elif mode == "avoid":
        brk = break_frame if break_frame is not None else (start_frame + end_frame) // 2
        for name, char, target in ((a.name, a, b_eye), (b.name, b, a_eye)):
            out[name].bone_frames.extend(gaze_frames(char, target, start_frame))
            out[name].bone_frames.extend(gaze_frames(char, target, brk))
        # b breaks contact: look down and to the side.
        away = (
            b_eye[0] + 6.0 * (1.0 if b.placement.position[0] <= a.placement.position[0] else -1.0),
            b_eye[1] - 5.0,
            b_eye[2] + 4.0,
        )
        out[b.name].bone_frames.extend(gaze_frames(b, away, brk + max(2, ease_frames)))
        out[b.name].bone_frames.extend(gaze_frames(b, away, end_frame))
        out[a.name].bone_frames.extend(gaze_frames(a, b_eye, end_frame))

    else:
        raise KeyError("mode must be one of: mutual, one_way, glance, avoid")

    for motion in out.values():
        motion.sort()
    return out


def build_group_gaze(
    characters: Sequence[Character],
    target: Vec3 | str,
    start_frame: int,
    end_frame: int,
    *,
    stagger_frames: int = 3,
) -> dict[str, VmdMotion]:
    """Everyone looks at a world point, or at a named cast member.

    ``stagger_frames`` offsets each head turn slightly.  Perfectly simultaneous
    head turns read as robotic; three frames of stagger reads as a crowd.
    """

    by_name = {c.name: c for c in characters}
    if isinstance(target, str):
        if target not in by_name:
            raise KeyError(f"gaze target {target!r} is not in the cast: {sorted(by_name)}")
        tgt_char = by_name[target]
        target_pos = tgt_char.placement.eye_position(eye_height=tgt_char.eye_height)
        watchers = [c for c in characters if c.name != target]
    else:
        target_pos = tuple(float(v) for v in target)  # type: ignore[assignment]
        watchers = list(characters)

    out: dict[str, VmdMotion] = {}
    for i, c in enumerate(watchers):
        motion = VmdMotion(model_name=c.name)
        delay = i * max(0, int(stagger_frames))
        eye = c.placement.eye_position(eye_height=c.eye_height)
        rotations = solve_gaze(eye, target_pos, forward=c.placement.facing_vector())
        for bone in ("両目", "頭", "首"):
            motion.bone_frames.append(make_bone_frame(bone, start_frame + delay))
        for bone, q in rotations.items():
            motion.bone_frames.append(
                make_bone_frame(bone, start_frame + delay + 6, rotation=q, easing="ease_out")
            )
            motion.bone_frames.append(make_bone_frame(bone, end_frame, rotation=q))
        motion.sort()
        out[c.name] = motion
    return out


# ---------------------------------------------------------------------------
# External parent (外部親 / OP)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ExternalParentLink:
    """One 外部親 registration: child model+bone follows parent model+bone from a frame."""

    frame: int
    child_model: str
    child_bone: str = "全ての親"
    parent_model: str | None = None
    parent_bone: str | None = None
    reason: str = ""

    @property
    def is_release(self) -> bool:
        """A link with no parent means "unparent here" (back to world space)."""
        return self.parent_model is None

    def to_dict(self) -> dict:
        return {
            "frame": self.frame,
            "child_model": self.child_model,
            "child_bone": self.child_bone,
            "parent_model": self.parent_model,
            "parent_bone": self.parent_bone,
            "release": self.is_release,
            "reason": self.reason,
        }

    def instruction(self) -> str:
        if self.is_release:
            return (
                f"Frame {self.frame}: select model '{self.child_model}', open the 外部親 panel, "
                f"set 親モデル to (none) and register. -> {self.reason}"
            )
        return (
            f"Frame {self.frame}: select model '{self.child_model}', open the 外部親 panel, "
            f"set 親モデル='{self.parent_model}', 親ボーン='{self.parent_bone}', "
            f"then press 登録. -> {self.reason}"
        )


@dataclass(slots=True)
class ExternalParentPlan:
    """An ordered checklist of 外部親 registrations.

    This is a *plan*, never an applied change: external-parent state lives in
    the .pmm and we do not rewrite .pmm structurally.  The user (or the GUI
    automation layer) performs these steps, which is also why every entry
    carries a human-readable ``instruction()``.
    """

    links: list[ExternalParentLink] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def sorted_links(self) -> list[ExternalParentLink]:
        return sorted(self.links, key=lambda link: (link.frame, link.child_model))

    def human_summary(self) -> str:
        lines = [f"External parent plan: {len(self.links)} registration(s)"]
        for link in self.sorted_links():
            lines.append("  " + link.instruction())
        for w in self.warnings:
            lines.append(f"  ! {w}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "links": [link.to_dict() for link in self.sorted_links()],
            "instructions": [link.instruction() for link in self.sorted_links()],
            "warnings": list(self.warnings),
            "notes": list(self.notes),
            "applied": False,
            "requires_user_approval": True,
        }


def build_external_parent_plan(
    links: Iterable[ExternalParentLink],
) -> ExternalParentPlan:
    """Validate a set of external-parent registrations.

    Catches the two mistakes that silently ruin a shot: a cycle (A parented to
    B while B is parented to A at the same time) and two parents claiming the
    same child on the same frame.
    """

    plan = ExternalParentPlan(links=list(links))

    # Duplicate child registrations on the same frame.
    seen: dict[tuple[int, str, str], int] = {}
    for link in plan.links:
        key = (link.frame, link.child_model, link.child_bone)
        seen[key] = seen.get(key, 0) + 1
    for (frame, child, bone), n in seen.items():
        if n > 1:
            plan.warnings.append(
                f"{n} registrations for '{child}'/{bone} at frame {frame}; "
                "MMD keeps only the last one."
            )

    # Cycles, evaluated as the state after each frame.
    active: dict[str, str] = {}
    for link in plan.sorted_links():
        if link.is_release:
            active.pop(link.child_model, None)
            continue
        active[link.child_model] = link.parent_model or ""
        # Walk up the chain looking for the child again.
        node = active.get(link.child_model)
        hops = 0
        while node and hops < 32:
            if node == link.child_model:
                plan.warnings.append(
                    f"Frame {link.frame}: parenting '{link.child_model}' to "
                    f"'{link.parent_model}' creates a cycle. MMD will not evaluate this correctly."
                )
                break
            node = active.get(node)
            hops += 1

    plan.notes.append(
        "Register external parents in frame order. MMD stores 外部親 keys per model, "
        "so select the child model before each registration."
    )
    plan.notes.append(
        "The child's 全ての親 bone must have a key at the switch frame or the transform "
        "will pop -- key it explicitly on both sides of the switch."
    )
    return plan


@dataclass(slots=True)
class HandoffSpec:
    """Prop passed from one character to another."""

    prop_model: str
    giver: str
    giver_bone: str = "右手先"
    receiver: str = ""
    receiver_bone: str = "左手先"
    grab_frame: int = 0
    release_frame: int = 0
    settle_frame: int | None = None
    drop_to_world: bool = False


def build_handoff(spec: HandoffSpec) -> ExternalParentPlan:
    """Full 外部親 timeline for hold -> hand over -> (optionally) place/throw.

    Three phases, and the middle one is the one people get wrong: there must be
    a registration at the exact release frame, otherwise the prop snaps back to
    world space for one frame and flickers.
    """

    if spec.release_frame < spec.grab_frame:
        raise ValueError("release_frame must be >= grab_frame")

    links: list[ExternalParentLink] = [
        ExternalParentLink(
            frame=spec.grab_frame,
            child_model=spec.prop_model,
            parent_model=spec.giver,
            parent_bone=spec.giver_bone,
            reason=f"{spec.giver} picks up / holds {spec.prop_model}",
        )
    ]

    if spec.receiver:
        links.append(
            ExternalParentLink(
                frame=spec.release_frame,
                child_model=spec.prop_model,
                parent_model=spec.receiver,
                parent_bone=spec.receiver_bone,
                reason=f"hand-off from {spec.giver} to {spec.receiver}",
            )
        )

    if spec.drop_to_world:
        settle = spec.settle_frame if spec.settle_frame is not None else spec.release_frame + 15
        links.append(
            ExternalParentLink(
                frame=settle,
                child_model=spec.prop_model,
                parent_model=None,
                parent_bone=None,
                reason=f"{spec.prop_model} is released into world space (placed or thrown)",
            )
        )

    plan = build_external_parent_plan(links)
    if spec.receiver and (spec.release_frame - spec.grab_frame) < 5:
        plan.warnings.append(
            "Hand-off window is under 5 frames; the transfer will read as a teleport. "
            "Allow ~10-20 frames of overlap where both hands are near the prop."
        )
    plan.notes.append(
        f"Key {spec.prop_model}'s 全ての親 at frames "
        f"{spec.grab_frame}, {spec.release_frame} to avoid a one-frame pop."
    )
    return plan


def describe_formations() -> dict:
    """Reference material for the LLM."""

    return {
        "formations": dict(sorted(FORMATION_PRESETS.items())),
        "gaze_modes": {
            "mutual": "both hold eye contact",
            "one_way": "a looks at b, b stays neutral",
            "glance": "チラ見 -- quick look and return",
            "avoid": "目を逸らす -- contact then b breaks away",
        },
        "units": {
            "scale": "1 MMD unit is roughly 8 cm; a default model is ~20 units tall",
            "default_spacing": DEFAULT_SPACING,
            "eye_height": "~16 units for a standard-proportion model",
        },
        "notes": [
            "World placement is keyed on 全ての親 only, never baked into every bone.",
            "External parent (外部親) state lives in the .pmm, so it is returned as a "
            "checklist plan rather than written to a VMD.",
        ],
    }
