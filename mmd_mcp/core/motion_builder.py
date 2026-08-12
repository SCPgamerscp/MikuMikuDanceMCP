"""Procedural motion synthesis, blending, smoothing and key reduction.

This is where "make her wave then bow" becomes actual keyframes. Two paths,
exactly as the spec requires:

* **library blending** -- take existing .vmd clips and stitch/blend/layer them,
* **zero-build** -- generate the pose mathematically for motions no library
  has (see :data:`POSE_LIBRARY` and :func:`build_procedural_motion`).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from ..parsers.vmd_parser import (
    DEFAULT_BONE_INTERPOLATION,
    BoneFrame,
    MorphFrame,
    VmdMotion,
)
from . import math_3d as m3
from .bone_names import normalize_bone_name, resolve_bone_group
from .math_3d import Quat, Vec3


# ---------------------------------------------------------------------------
# Keyframe primitives
# ---------------------------------------------------------------------------

def make_bone_frame(
    name: str,
    frame: int,
    *,
    position: Vec3 = (0.0, 0.0, 0.0),
    rotation_euler: Vec3 | None = None,
    rotation: Quat | None = None,
    easing: str | None = None,
    bezier: tuple[int, int, int, int] | None = None,
) -> BoneFrame:
    """Build a :class:`BoneFrame` from friendly (degrees / preset) inputs.

    *name* is normalized to its canonical Japanese form when it is recognised
    (``"head"`` / ``"LeftArm"`` / ``"J_Bip_C_Head"`` all become ``"頭"``); an
    unrecognised name is kept verbatim so model-specific extra bones still work.
    """
    canonical = normalize_bone_name(name)
    if canonical:
        name = canonical

    if rotation is None:
        if rotation_euler is not None:
            rotation = m3.quat_from_euler(*rotation_euler)
        else:
            rotation = m3.IDENTITY_QUAT

    bf = BoneFrame(
        name=name,
        frame=int(frame),
        position=m3.vec3(position),
        rotation=m3.quat_normalize(rotation),
        interpolation=DEFAULT_BONE_INTERPOLATION,
    )

    control = bezier
    if control is None and easing is not None:
        control = m3.easing_preset(easing)
    if control is not None:
        for channel in range(4):
            bf.set_bezier(channel, *control)
    return bf


def interpolate_bone_frames(
    a: BoneFrame,
    b: BoneFrame,
    frame: int,
    *,
    mode: str = "smart",
) -> BoneFrame:
    """Sample the curve between two keys at *frame*.

    ``mode="smart"``  -> Slerp + the key's own Bezier easing (high quality)
    ``mode="simple"`` -> Nlerp + linear time (cheap; the spec's fast path)
    """
    if b.frame == a.frame:
        return a.copy(frame=frame)

    t_linear = m3.normalized_time(frame, a.frame, b.frame)

    if mode == "simple":
        rotation = m3.quat_nlerp(a.rotation, b.rotation, t_linear)
        position = m3.vec_lerp(a.position, b.position, t_linear)
    else:
        # Each channel carries its own Bezier in MMD; honour them.
        px, py, pz = (
            m3.bezier_evaluate(*b.get_bezier(c), t_linear) for c in range(3)
        )
        tr = m3.bezier_evaluate(*b.get_bezier(3), t_linear)
        position = (
            a.position[0] + (b.position[0] - a.position[0]) * px,
            a.position[1] + (b.position[1] - a.position[1]) * py,
            a.position[2] + (b.position[2] - a.position[2]) * pz,
        )
        rotation = m3.quat_slerp(a.rotation, b.rotation, tr)

    return BoneFrame(
        name=a.name,
        frame=int(frame),
        position=position,
        rotation=rotation,
        interpolation=b.interpolation,
    )


def sample_bone_at(frames: Sequence[BoneFrame], frame: int, mode: str = "smart") -> BoneFrame | None:
    """Evaluate a sorted bone track at an arbitrary frame."""
    if not frames:
        return None
    ordered = sorted(frames, key=lambda f: f.frame)
    if frame <= ordered[0].frame:
        return ordered[0].copy(frame=frame)
    if frame >= ordered[-1].frame:
        return ordered[-1].copy(frame=frame)
    for a, b in zip(ordered, ordered[1:]):
        if a.frame <= frame <= b.frame:
            return interpolate_bone_frames(a, b, frame, mode=mode)
    return ordered[-1].copy(frame=frame)


# ---------------------------------------------------------------------------
# Blending / composition
# ---------------------------------------------------------------------------

def blend_motions(
    base: VmdMotion,
    overlay: VmdMotion,
    *,
    weight: float = 0.5,
    bones: Sequence[str] | None = None,
    mode: str = "smart",
) -> VmdMotion:
    """Blend *overlay* into *base* at *weight* (0 = base, 1 = overlay).

    When *bones* is given, only those bones are blended -- this is the
    "upper body from A, lower body from B" workflow.
    """
    weight = m3.clamp(weight, 0.0, 1.0)
    selected = set(bones) if bones else None

    out = VmdMotion(
        model_name=base.model_name,
        morph_frames=list(base.morph_frames),
        camera_frames=list(base.camera_frames),
        light_frames=list(base.light_frames),
        self_shadow_frames=list(base.self_shadow_frames),
        show_ik_frames=list(base.show_ik_frames),
    )

    base_tracks: dict[str, list[BoneFrame]] = {}
    for f in base.bone_frames:
        base_tracks.setdefault(f.name, []).append(f)
    overlay_tracks: dict[str, list[BoneFrame]] = {}
    for f in overlay.bone_frames:
        overlay_tracks.setdefault(f.name, []).append(f)

    for name in set(base_tracks) | set(overlay_tracks):
        if selected is not None and name not in selected:
            # Not part of the blend: pass the base track through untouched.
            out.bone_frames.extend(f.copy() for f in base_tracks.get(name, []))
            continue

        b_track = base_tracks.get(name, [])
        o_track = overlay_tracks.get(name, [])
        if not o_track:
            out.bone_frames.extend(f.copy() for f in b_track)
            continue
        if not b_track:
            for f in o_track:
                out.bone_frames.append(
                    f.copy(
                        position=m3.vec_scale(f.position, weight),
                        rotation=m3.quat_slerp(m3.IDENTITY_QUAT, f.rotation, weight),
                    )
                )
            continue

        frames = sorted({f.frame for f in b_track} | {f.frame for f in o_track})
        for frame in frames:
            bf = sample_bone_at(b_track, frame, mode)
            of = sample_bone_at(o_track, frame, mode)
            if bf is None or of is None:
                continue
            out.bone_frames.append(
                BoneFrame(
                    name=name,
                    frame=frame,
                    position=m3.vec_lerp(bf.position, of.position, weight),
                    rotation=(
                        m3.quat_slerp(bf.rotation, of.rotation, weight)
                        if mode == "smart"
                        else m3.quat_nlerp(bf.rotation, of.rotation, weight)
                    ),
                    interpolation=bf.interpolation,
                )
            )

    return out.sort()


def additive_layer(base: VmdMotion, layer: VmdMotion, *, weight: float = 1.0) -> VmdMotion:
    """Add *layer*'s rotations on top of *base* instead of replacing them.

    Use this for e.g. adding a breathing bob or a nod on top of a dance.
    """
    out = VmdMotion(
        model_name=base.model_name,
        morph_frames=list(base.morph_frames) + list(layer.morph_frames),
        camera_frames=list(base.camera_frames),
        light_frames=list(base.light_frames),
        self_shadow_frames=list(base.self_shadow_frames),
        show_ik_frames=list(base.show_ik_frames),
    )

    base_tracks: dict[str, list[BoneFrame]] = {}
    for f in base.bone_frames:
        base_tracks.setdefault(f.name, []).append(f)

    layer_tracks: dict[str, list[BoneFrame]] = {}
    for f in layer.bone_frames:
        layer_tracks.setdefault(f.name, []).append(f)

    for name in set(base_tracks) | set(layer_tracks):
        b_track = base_tracks.get(name, [])
        l_track = layer_tracks.get(name, [])
        if not l_track:
            out.bone_frames.extend(f.copy() for f in b_track)
            continue

        frames = sorted({f.frame for f in b_track} | {f.frame for f in l_track})
        for frame in frames:
            bf = sample_bone_at(b_track, frame) if b_track else None
            lf = sample_bone_at(l_track, frame)
            if lf is None:
                continue
            add_rot = (
                m3.quat_slerp(m3.IDENTITY_QUAT, lf.rotation, weight) if weight != 1.0
                else lf.rotation
            )
            if bf is None:
                out.bone_frames.append(lf.copy(frame=frame, rotation=add_rot))
            else:
                out.bone_frames.append(
                    BoneFrame(
                        name=name,
                        frame=frame,
                        position=m3.vec_add(bf.position, m3.vec_scale(lf.position, weight)),
                        rotation=m3.quat_multiply(add_rot, bf.rotation),
                        interpolation=bf.interpolation,
                    )
                )

    return out.sort()


def concatenate_motions(
    clips: Sequence[VmdMotion],
    *,
    transition_frames: int = 15,
    easing: str = "ease_in_out",
    gap_frames: int = 0,
) -> VmdMotion:
    """Play clips back to back with a cross-fade between each pair."""
    if not clips:
        return VmdMotion()
    if len(clips) == 1:
        # Return a copy, never the caller's object: the result is expected to be
        # independently editable, and aliasing here would let a later edit reach
        # back into the source clip.
        only = clips[0]
        return VmdMotion(
            model_name=only.model_name,
            bone_frames=[f.copy() for f in only.bone_frames],
            morph_frames=[MorphFrame(name=f.name, frame=f.frame, weight=f.weight)
                          for f in only.morph_frames],
        )

    out = VmdMotion(model_name=clips[0].model_name)
    cursor = 0

    for i, clip in enumerate(clips):
        shifted = VmdMotion(
            model_name=clip.model_name,
            bone_frames=[f.copy(frame=f.frame + cursor) for f in clip.bone_frames],
            morph_frames=[
                MorphFrame(name=m.name, frame=m.frame + cursor, weight=m.weight)
                for m in clip.morph_frames
            ],
        )

        if i == 0:
            out.bone_frames.extend(shifted.bone_frames)
            out.morph_frames.extend(shifted.morph_frames)
        else:
            _crossfade_into(out, shifted, cursor, transition_frames, easing)

        cursor += clip.max_frame + gap_frames
        if i + 1 < len(clips):
            cursor -= transition_frames

    return out.sort()


def _crossfade_into(
    out: VmdMotion, incoming: VmdMotion, start: int, transition: int, easing: str
) -> None:
    """Blend *incoming* over the tail of *out* across *transition* frames."""
    if transition <= 0:
        out.bone_frames.extend(incoming.bone_frames)
        out.morph_frames.extend(incoming.morph_frames)
        return

    end = start + transition
    existing: dict[str, list[BoneFrame]] = {}
    for f in out.bone_frames:
        existing.setdefault(f.name, []).append(f)

    incoming_tracks: dict[str, list[BoneFrame]] = {}
    for f in incoming.bone_frames:
        incoming_tracks.setdefault(f.name, []).append(f)

    # Drop any outgoing keys that fall inside the transition window.
    out.bone_frames = [f for f in out.bone_frames if f.frame <= start]

    for name, in_track in incoming_tracks.items():
        old_track = existing.get(name, [])
        last_old = sample_bone_at(old_track, start) if old_track else None

        for step in range(transition + 1):
            frame = start + step
            t = m3.apply_easing(easing, step / transition)
            new_f = sample_bone_at(in_track, frame)
            if new_f is None:
                continue
            if last_old is None:
                out.bone_frames.append(new_f)
                continue
            out.bone_frames.append(
                BoneFrame(
                    name=name,
                    frame=frame,
                    position=m3.vec_lerp(last_old.position, new_f.position, t),
                    rotation=m3.quat_slerp(last_old.rotation, new_f.rotation, t),
                    interpolation=new_f.interpolation,
                )
            )
        out.bone_frames.extend(f.copy() for f in in_track if f.frame > end)

    out.morph_frames.extend(incoming.morph_frames)


# ---------------------------------------------------------------------------
# Cleanup: smoothing, jitter/gimbal repair, key reduction
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CleanupReport:
    smoothed_bones: list[str] = field(default_factory=list)
    fixed_jumps: dict[str, list[int]] = field(default_factory=dict)
    keys_before: int = 0
    keys_after: int = 0

    @property
    def keys_removed(self) -> int:
        return self.keys_before - self.keys_after

    @property
    def reduction_percent(self) -> float:
        if self.keys_before == 0:
            return 0.0
        return round(100.0 * self.keys_removed / self.keys_before, 2)

    def to_dict(self) -> dict:
        return {
            "smoothed_bones": self.smoothed_bones,
            "fixed_rotation_jumps": self.fixed_jumps,
            "keys_before": self.keys_before,
            "keys_after": self.keys_after,
            "keys_removed": self.keys_removed,
            "reduction_percent": self.reduction_percent,
        }


def smooth_motion(
    motion: VmdMotion,
    *,
    window: int = 3,
    bones: Sequence[str] | None = None,
    fix_gimbal_jumps: bool = True,
    jump_threshold_deg: float = 90.0,
) -> tuple[VmdMotion, CleanupReport]:
    """Remove jitter and repair rotation flips.

    Motion captured from video (MediaPipe etc.) is noisy; averaging in
    quaternion space with hemisphere alignment removes the shake without the
    "swimming" that per-Euler-axis filtering causes.
    """
    report = CleanupReport(keys_before=len(motion.bone_frames))
    selected = set(bones) if bones else None

    tracks: dict[str, list[BoneFrame]] = {}
    for f in motion.bone_frames:
        tracks.setdefault(f.name, []).append(f)

    out_frames: list[BoneFrame] = []
    for name, track in tracks.items():
        track.sort(key=lambda f: f.frame)
        if selected is not None and name not in selected or len(track) < 3:
            out_frames.extend(f.copy() for f in track)
            continue

        rotations = [f.rotation for f in track]
        if fix_gimbal_jumps:
            jumps = m3.detect_rotation_jumps(rotations, jump_threshold_deg)
            if jumps:
                report.fixed_jumps[name] = jumps
                for idx in jumps:
                    if 0 < idx < len(rotations) - 1:
                        rotations[idx] = m3.quat_slerp(
                            rotations[idx - 1], rotations[idx + 1], 0.5
                        )

        smoothed = m3.smooth_quaternion_series(rotations, window)

        half = max(1, window // 2)
        positions = [f.position for f in track]
        smoothed_pos: list[Vec3] = []
        for i in range(len(positions)):
            lo, hi = max(0, i - half), min(len(positions), i + half + 1)
            chunk = positions[lo:hi]
            smoothed_pos.append(
                (
                    sum(p[0] for p in chunk) / len(chunk),
                    sum(p[1] for p in chunk) / len(chunk),
                    sum(p[2] for p in chunk) / len(chunk),
                )
            )

        report.smoothed_bones.append(name)
        for i, f in enumerate(track):
            out_frames.append(f.copy(rotation=smoothed[i], position=smoothed_pos[i]))

    result = VmdMotion(
        model_name=motion.model_name,
        bone_frames=out_frames,
        morph_frames=list(motion.morph_frames),
        camera_frames=list(motion.camera_frames),
        light_frames=list(motion.light_frames),
        self_shadow_frames=list(motion.self_shadow_frames),
        show_ik_frames=list(motion.show_ik_frames),
    )
    report.keys_after = len(out_frames)
    return result.sort(), report


def reduce_keys(
    motion: VmdMotion,
    *,
    rotation_tolerance_deg: float = 0.35,
    position_tolerance: float = 0.01,
    keep_first_last: bool = True,
    bones: Sequence[str] | None = None,
) -> tuple[VmdMotion, CleanupReport]:
    """Drop keys that linear interpolation already reproduces.

    Classic Ramer-Douglas-Peucker logic adapted to rotation+translation: a key
    survives only if removing it would move the pose by more than the
    tolerance at that frame.
    """
    report = CleanupReport(keys_before=len(motion.bone_frames))
    selected = set(bones) if bones else None

    tracks: dict[str, list[BoneFrame]] = {}
    for f in motion.bone_frames:
        tracks.setdefault(f.name, []).append(f)

    kept: list[BoneFrame] = []
    for name, track in tracks.items():
        track.sort(key=lambda f: f.frame)
        if (selected is not None and name not in selected) or len(track) <= 2:
            kept.extend(f.copy() for f in track)
            continue

        keep_flags = [False] * len(track)
        keep_flags[0] = keep_flags[-1] = True

        def recurse(lo: int, hi: int) -> None:
            if hi - lo < 2:
                return
            worst_idx, worst_err = -1, 0.0
            a, b = track[lo], track[hi]
            for i in range(lo + 1, hi):
                probe = interpolate_bone_frames(a, b, track[i].frame, mode="simple")
                rot_err = m3.quat_angle_between(probe.rotation, track[i].rotation)
                pos_err = m3.vec_distance(probe.position, track[i].position)
                err = max(
                    rot_err / max(rotation_tolerance_deg, 1e-6),
                    pos_err / max(position_tolerance, 1e-9),
                )
                if err > worst_err:
                    worst_idx, worst_err = i, err
            if worst_idx >= 0 and worst_err > 1.0:
                keep_flags[worst_idx] = True
                recurse(lo, worst_idx)
                recurse(worst_idx, hi)

        recurse(0, len(track) - 1)
        if not keep_first_last:
            keep_flags[0] = keep_flags[-1] = True
        kept.extend(track[i].copy() for i, flag in enumerate(keep_flags) if flag)

    result = VmdMotion(
        model_name=motion.model_name,
        bone_frames=kept,
        morph_frames=list(motion.morph_frames),
        camera_frames=list(motion.camera_frames),
        light_frames=list(motion.light_frames),
        self_shadow_frames=list(motion.self_shadow_frames),
        show_ik_frames=list(motion.show_ik_frames),
    )
    report.keys_after = len(kept)
    return result.sort(), report


def resample(motion: VmdMotion, *, step: int = 1, mode: str = "smart") -> VmdMotion:
    """Bake the motion onto a fixed frame grid (useful before export)."""
    if step < 1:
        raise ValueError("step must be >= 1")

    tracks: dict[str, list[BoneFrame]] = {}
    for f in motion.bone_frames:
        tracks.setdefault(f.name, []).append(f)

    out = VmdMotion(
        model_name=motion.model_name,
        morph_frames=list(motion.morph_frames),
        camera_frames=list(motion.camera_frames),
        light_frames=list(motion.light_frames),
    )
    end = motion.max_frame
    for name, track in tracks.items():
        track.sort(key=lambda f: f.frame)
        for frame in range(track[0].frame, end + 1, step):
            sampled = sample_bone_at(track, frame, mode)
            if sampled is not None:
                out.bone_frames.append(sampled)
    return out.sort()


# ---------------------------------------------------------------------------
# Procedural "zero build" pose library
# ---------------------------------------------------------------------------

#: A pose is ``bone -> (euler_degrees, position_offset)``.
Pose = dict[str, tuple[Vec3, Vec3]]


def _pose(**bones: Vec3) -> Pose:
    return {name: (euler, (0.0, 0.0, 0.0)) for name, euler in bones.items()}


POSE_LIBRARY: dict[str, Pose] = {
    "rest": {},
    "t_pose": _pose(**{"左腕": (0.0, 0.0, 35.0), "右腕": (0.0, 0.0, -35.0)}),
    "bow_shallow": _pose(**{"上半身": (15.0, 0.0, 0.0), "頭": (5.0, 0.0, 0.0)}),
    "bow_deep": _pose(
        **{"上半身": (35.0, 0.0, 0.0), "上半身2": (10.0, 0.0, 0.0), "頭": (10.0, 0.0, 0.0),
           "左腕": (0.0, 0.0, 10.0), "右腕": (0.0, 0.0, -10.0)}
    ),
    "wave_up": _pose(
        **{"右腕": (0.0, 0.0, -95.0), "右ひじ": (0.0, -35.0, -20.0), "右手首": (0.0, 0.0, -10.0)}
    ),
    "wave_out": _pose(
        **{"右腕": (0.0, 0.0, -95.0), "右ひじ": (0.0, -35.0, 20.0), "右手首": (0.0, 0.0, 15.0)}
    ),
    "nod_down": _pose(**{"頭": (12.0, 0.0, 0.0), "首": (6.0, 0.0, 0.0)}),
    "nod_up": _pose(**{"頭": (-4.0, 0.0, 0.0), "首": (-2.0, 0.0, 0.0)}),
    "shake_left": _pose(**{"頭": (0.0, -18.0, 0.0), "首": (0.0, -6.0, 0.0)}),
    "shake_right": _pose(**{"頭": (0.0, 18.0, 0.0), "首": (0.0, 6.0, 0.0)}),
    "tilt_head": _pose(**{"頭": (0.0, 0.0, 12.0), "首": (0.0, 0.0, 5.0)}),
    "point_forward": _pose(
        **{"右腕": (0.0, -20.0, -75.0), "右ひじ": (0.0, -10.0, 0.0), "右手首": (0.0, 0.0, 0.0)}
    ),
    "arms_crossed": _pose(
        **{"左腕": (0.0, 25.0, 55.0), "右腕": (0.0, -25.0, -55.0),
           "左ひじ": (0.0, 75.0, 0.0), "右ひじ": (0.0, -75.0, 0.0)}
    ),
    "hands_on_hips": _pose(
        **{"左腕": (0.0, 0.0, 55.0), "右腕": (0.0, 0.0, -55.0),
           "左ひじ": (0.0, 70.0, 20.0), "右ひじ": (0.0, -70.0, -20.0)}
    ),
    "think": _pose(
        **{"右腕": (0.0, 0.0, -60.0), "右ひじ": (0.0, -110.0, -25.0),
           "頭": (5.0, 12.0, 0.0), "上半身": (3.0, 0.0, 0.0)}
    ),
    "shrug": _pose(
        **{"左肩": (0.0, 0.0, -12.0), "右肩": (0.0, 0.0, 12.0),
           "左腕": (0.0, 0.0, 20.0), "右腕": (0.0, 0.0, -20.0),
           "左ひじ": (0.0, 45.0, 0.0), "右ひじ": (0.0, -45.0, 0.0)}
    ),
    "cheer": _pose(
        **{"左腕": (0.0, 0.0, 145.0), "右腕": (0.0, 0.0, -145.0),
           "左ひじ": (0.0, 15.0, 0.0), "右ひじ": (0.0, -15.0, 0.0),
           "上半身": (-5.0, 0.0, 0.0), "頭": (-8.0, 0.0, 0.0)}
    ),
    "lean_forward": _pose(**{"上半身": (18.0, 0.0, 0.0), "下半身": (-5.0, 0.0, 0.0)}),
    "lean_back": _pose(**{"上半身": (-12.0, 0.0, 0.0), "頭": (-5.0, 0.0, 0.0)}),
    "look_away": _pose(**{"頭": (0.0, 35.0, -5.0), "首": (0.0, 12.0, 0.0)}),
    "breathe_in": _pose(**{"上半身": (-2.5, 0.0, 0.0), "上半身2": (-1.5, 0.0, 0.0)}),
    "breathe_out": _pose(**{"上半身": (1.0, 0.0, 0.0), "上半身2": (0.5, 0.0, 0.0)}),
}


def pose_to_frames(pose: Pose, frame: int, *, easing: str = "ease_in_out") -> list[BoneFrame]:
    return [
        make_bone_frame(name, frame, rotation_euler=euler, position=offset, easing=easing)
        for name, (euler, offset) in pose.items()
    ]


@dataclass(slots=True)
class MotionStep:
    """One beat of a procedural sequence."""

    pose: str | Pose
    frame: int
    easing: str = "ease_in_out"
    hold_frames: int = 0


def resolve_pose(name: str) -> Pose:
    """Look a pose up by name, tolerating spacing/case differences.

    ``"T Pose"``, ``"tpose"`` and ``"t_pose"`` are the same request. An unknown
    name raises with the full list rather than a bare ``KeyError``, because the
    caller is usually an LLM that can retry correctly if it is told the options.
    """
    key = str(name).strip().lower()
    if key in POSE_LIBRARY:
        return POSE_LIBRARY[key]

    def squash(text: str) -> str:
        return text.replace("_", "").replace("-", "").replace(" ", "")

    squashed = squash(key)
    for candidate, pose in POSE_LIBRARY.items():
        if squash(candidate) == squashed:
            return pose

    raise KeyError(f"Unknown pose '{name}'. Available poses: {sorted(POSE_LIBRARY)}")


def build_procedural_motion(
    steps: Sequence[MotionStep],
    *,
    model_name: str = "",
    return_to_rest: bool = True,
    rest_frames: int = 15,
) -> VmdMotion:
    """Turn a list of named poses + timings into a complete VmdMotion.

    Every bone touched anywhere in the sequence gets a key at *every* step, so
    limbs never drift: a bone that is not part of a given pose is explicitly
    keyed back to its rest orientation there.
    """
    motion = VmdMotion(model_name=model_name)
    if not steps:
        return motion

    resolved: list[tuple[Pose, int, str, int]] = []
    all_bones: set[str] = set()
    for step in steps:
        pose = resolve_pose(step.pose) if isinstance(step.pose, str) else step.pose
        resolved.append((pose, step.frame, step.easing, step.hold_frames))
        all_bones.update(pose)

    if not all_bones:
        return motion

    for pose, frame, easing, hold in resolved:
        for bone in all_bones:
            euler, offset = pose.get(bone, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
            motion.add_bone_frame(
                make_bone_frame(bone, frame, rotation_euler=euler,
                                position=offset, easing=easing)
            )
            if hold > 0:
                motion.add_bone_frame(
                    make_bone_frame(bone, frame + hold, rotation_euler=euler,
                                    position=offset, easing="linear")
                )

    if return_to_rest:
        last = max(f + h for _, f, _, h in resolved)
        for bone in all_bones:
            motion.add_bone_frame(
                make_bone_frame(bone, last + rest_frames, easing="ease_out")
            )

    return motion.sort()


# ---------------------------------------------------------------------------
# Named gesture generators (the "zero build" path)
# ---------------------------------------------------------------------------

def build_wave(start: int = 0, *, cycles: int = 3, cycle_frames: int = 12,
               model_name: str = "") -> VmdMotion:
    """A hand wave: raise, oscillate, lower."""
    steps = [MotionStep("rest", start), MotionStep("wave_up", start + 10, "ease_out")]
    frame = start + 10
    for i in range(cycles):
        frame += cycle_frames
        steps.append(MotionStep("wave_out" if i % 2 == 0 else "wave_up", frame, "ease_in_out"))
    steps.append(MotionStep("rest", frame + 15, "ease_in"))
    return build_procedural_motion(steps, model_name=model_name, return_to_rest=False)


def build_nod(start: int = 0, *, times: int = 2, speed_frames: int = 8,
              model_name: str = "") -> VmdMotion:
    steps = [MotionStep("rest", start)]
    frame = start
    for _ in range(times):
        frame += speed_frames
        steps.append(MotionStep("nod_down", frame, "ease_in_out"))
        frame += speed_frames
        steps.append(MotionStep("nod_up", frame, "ease_in_out"))
    steps.append(MotionStep("rest", frame + speed_frames, "ease_out"))
    return build_procedural_motion(steps, model_name=model_name, return_to_rest=False)


def build_head_shake(start: int = 0, *, times: int = 2, speed_frames: int = 9,
                     model_name: str = "") -> VmdMotion:
    steps = [MotionStep("rest", start)]
    frame = start
    for _ in range(times):
        frame += speed_frames
        steps.append(MotionStep("shake_left", frame, "ease_in_out"))
        frame += speed_frames
        steps.append(MotionStep("shake_right", frame, "ease_in_out"))
    steps.append(MotionStep("rest", frame + speed_frames, "ease_out"))
    return build_procedural_motion(steps, model_name=model_name, return_to_rest=False)


def build_bow(start: int = 0, *, depth: str = "shallow", hold_frames: int = 12,
              model_name: str = "") -> VmdMotion:
    pose = "bow_deep" if depth == "deep" else "bow_shallow"
    steps = [
        MotionStep("rest", start),
        MotionStep(pose, start + 18, "ease_in_out", hold_frames=hold_frames),
        MotionStep("rest", start + 18 + hold_frames + 18, "ease_in_out"),
    ]
    return build_procedural_motion(steps, model_name=model_name, return_to_rest=False)


def build_breathing(
    duration_frames: int,
    *,
    start: int = 0,
    period_frames: int = 90,
    amplitude: float = 1.0,
    model_name: str = "",
) -> VmdMotion:
    """A subtle idle breathing loop -- meant to be additively layered."""
    motion = VmdMotion(model_name=model_name)
    frame = start
    half = max(1, period_frames // 2)
    inhale = True
    while frame <= start + duration_frames:
        pose_name = "breathe_in" if inhale else "breathe_out"
        for bone, (euler, _) in POSE_LIBRARY[pose_name].items():
            motion.add_bone_frame(
                make_bone_frame(
                    bone, frame,
                    rotation_euler=m3.vec_scale(euler, amplitude),
                    easing="ease_in_out",
                )
            )
        frame += half
        inhale = not inhale
    return motion.sort()


def build_idle_sway(
    duration_frames: int,
    *,
    start: int = 0,
    period_frames: int = 120,
    amplitude_deg: float = 1.8,
    seed: int | None = None,
    model_name: str = "",
) -> VmdMotion:
    """Low-amplitude pseudo-random body sway that keeps a character alive."""
    rng = random.Random(seed)
    motion = VmdMotion(model_name=model_name)
    bones = ["センター", "上半身", "頭"]
    frame = start
    while frame <= start + duration_frames:
        phase = (frame - start) / max(1, period_frames) * math.tau
        for i, bone in enumerate(bones):
            damp = 1.0 - i * 0.25
            jitter = rng.uniform(-0.25, 0.25)
            euler = (
                math.sin(phase * 0.7 + i) * amplitude_deg * 0.4 * damp,
                math.sin(phase + i * 0.6) * amplitude_deg * damp + jitter,
                math.cos(phase * 0.5 + i) * amplitude_deg * 0.5 * damp,
            )
            pos = (0.0, 0.0, 0.0)
            if bone == "センター":
                pos = (math.sin(phase) * 0.06 * damp, 0.0, 0.0)
            motion.add_bone_frame(
                make_bone_frame(bone, frame, rotation_euler=euler, position=pos,
                                easing="ease_in_out")
            )
        frame += max(6, period_frames // 8)
    return motion.sort()


GESTURE_BUILDERS: dict[str, Callable[..., VmdMotion]] = {
    "wave": build_wave,
    "nod": build_nod,
    "shake_head": build_head_shake,
    "bow": build_bow,
    "breathing": build_breathing,
    "idle_sway": build_idle_sway,
}


#: Builders that describe a *continuous* state rather than a discrete action, so
#: they need a duration.  Two seconds of it is a sane default when the caller
#: (or the LLM) does not say how long.
_DURATION_GESTURES: dict[str, int] = {"breathing": 180, "idle_sway": 180}


def build_gesture(name: str, **kwargs) -> VmdMotion:
    key = name.strip().lower()
    if key in GESTURE_BUILDERS:
        if key in _DURATION_GESTURES and "duration_frames" not in kwargs:
            kwargs["duration_frames"] = _DURATION_GESTURES[key]
        return GESTURE_BUILDERS[key](**kwargs)
    if key in POSE_LIBRARY:
        start = int(kwargs.get("start", 0))
        hold = int(kwargs.get("hold_frames", 20))
        return build_procedural_motion(
            [
                MotionStep("rest", start),
                MotionStep(key, start + 15, "ease_in_out", hold_frames=hold),
                MotionStep("rest", start + 15 + hold + 15, "ease_in_out"),
            ],
            model_name=str(kwargs.get("model_name", "")),
            return_to_rest=False,
        )
    raise KeyError(
        f"Unknown gesture '{name}'. Builders: {sorted(GESTURE_BUILDERS)}; "
        f"poses: {sorted(POSE_LIBRARY)}"
    )


def apply_bone_filter(motion: VmdMotion, group: str, *, keep: bool = True) -> VmdMotion:
    """Keep (or strip) a named body group -- 'upper_body', 'legs', 'fingers'..."""
    return motion.filter_bones(resolve_bone_group(group), keep=keep)


def iter_bone_tracks(motion: VmdMotion) -> Iterable[tuple[str, list[BoneFrame]]]:
    tracks: dict[str, list[BoneFrame]] = {}
    for f in motion.bone_frames:
        tracks.setdefault(f.name, []).append(f)
    for name, track in tracks.items():
        yield name, sorted(track, key=lambda f: f.frame)
