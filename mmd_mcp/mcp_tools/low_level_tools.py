"""Low-level MCP tools: one primitive operation each.

These are the tools an LLM reaches for when it knows exactly what it wants:
add a bone key, set a Bezier handle, change the light colour, assign an MME
effect.  They map almost one-to-one onto MMD concepts.

The high-level tools in :mod:`.high_level_tools` are built out of these, and an
LLM is free to mix both in one session -- generate a dance with one high-level
call, then nudge a single key with a low-level one.

Every tool returns a dict (see :mod:`._common`).  Anything that writes to disk
is approval-gated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ..config import get_config
from ..core import bone_names as bn
from ..core import collision, ik_solver, lighting, math_3d, motion_builder
from ..core.math_3d import quat_from_euler, quat_to_euler
from ..parsers.pmm_parser import backup_pmm, patch_pmm, read_pmm
from ..parsers.pmx_parser import read_pmx
from ..parsers.vmd_parser import (
    BoneFrame,
    MorphFrame,
    VmdMotion,
    read_vmd,
    serialize_vmd,
    write_vmd,
)
from ..security import get_approval_manager
from ._common import (
    ToolError,
    as_int_list,
    as_vec3,
    fail,
    ok,
    progress,
    resolve_input_path,
    resolve_output_path,
    run_plugin_filter,
    tool_result,
)

__all__ = [
    "read_motion",
    "read_model",
    "read_project",
    "save_motion",
    "add_bone_keyframe",
    "add_morph_keyframe",
    "set_interpolation",
    "delete_keyframes",
    "shift_frames",
    "filter_bones",
    "mirror_bone_names",
    "list_easing_presets",
    "list_standard_bones",
    "normalize_name",
    "solve_ik_chain",
    "compute_gaze",
    "check_pose",
    "set_light",
    "add_light_keyframes",
    "assign_mme_effect",
    "set_environment",
    "register_external_parent",
    "update_project",
    "convert_euler_quaternion",
    "LOW_LEVEL_TOOLS",
]


# ---------------------------------------------------------------------------
# An in-memory motion cache
# ---------------------------------------------------------------------------
#
# LLM tool calls are stateless, so without this every "add one key" call would
# have to re-read and re-write the whole VMD.  Motions live here under a handle
# and are only written to disk when the user approves a save.

_MOTIONS: dict[str, VmdMotion] = {}
_COUNTER = {"n": 0}


def _new_handle(prefix: str = "motion") -> str:
    _COUNTER["n"] += 1
    return f"{prefix}_{_COUNTER['n']:04d}"


def _store(motion: VmdMotion, handle: str | None = None) -> str:
    h = handle or _new_handle()
    _MOTIONS[h] = motion
    return h


def get_motion(handle: str) -> VmdMotion:
    """Fetch a cached motion, with a message that tells the LLM how to recover."""

    if handle in _MOTIONS:
        return _MOTIONS[handle]
    raise ToolError(
        f"unknown motion handle {handle!r}",
        hint=(
            "Handles come from read_motion() or a generate_* tool and live only for this "
            f"session. Currently open: {sorted(_MOTIONS) or 'none'}."
        ),
        open_handles=sorted(_MOTIONS),
    )


def put_motion(motion: VmdMotion, handle: str | None = None) -> str:
    return _store(motion, handle)


def clear_motions() -> int:
    n = len(_MOTIONS)
    _MOTIONS.clear()
    return n


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


@tool_result
def read_motion(path: str) -> dict:
    """Read a .vmd file and return a summary plus a handle for further edits."""

    resolved = resolve_input_path(path, kind="motion")
    motion = read_vmd(resolved)
    motion = run_plugin_filter("after_motion_load", motion, str(resolved))
    handle = _store(motion)
    return ok(handle=handle, **motion.summary())


@tool_result
def read_model(path: str, *, include_bone_list: bool = True) -> dict:
    """Read a .pmx model's bones, morphs and metadata."""

    resolved = resolve_input_path(path, kind="model")
    model = read_pmx(resolved, bones_only=True)
    payload = model.summary()
    if include_bone_list:
        payload["bones"] = model.bone_names()
        payload["morphs"] = model.morph_names()
        payload["ik_bones"] = [b.name for b in model.ik_bones()]
    payload["height_estimate"] = round(model.height_estimate(), 3)
    return ok(**payload)


@tool_result
def read_project(path: str) -> dict:
    """Read a .pmm project's model list and output settings (read-only, safe)."""

    resolved = resolve_input_path(path, kind="project")
    project = read_pmm(resolved)
    return ok(**project.summary())


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


@tool_result
def save_motion(
    handle: str,
    output_path: str,
    *,
    approval_token: str | None = None,
    sort: bool = True,
) -> dict:
    """Write a cached motion to a .vmd file.  **Requires user approval.**"""

    motion = get_motion(handle)
    target = resolve_output_path(output_path, default_subdir="output", default_suffix=".vmd")

    motion = run_plugin_filter("before_motion_save", motion, str(target))
    data = serialize_vmd(motion, sort=sort)

    get_approval_manager().guard(
        "file_write",
        summary=f"Save motion to {target.name} ({len(motion.bone_frames)} bone keys, "
                f"{len(motion.morph_frames)} morph keys, {len(data) / 1024:.0f} KB)",
        approval_token=approval_token,
        path=str(target),
        bone_frames=len(motion.bone_frames),
        morph_frames=len(motion.morph_frames),
        size_bytes=len(data),
        overwrites=target.exists(),
    )

    progress("VMD書き込み中", 0.8, target.name)
    written = write_vmd(motion, target, sort=sort)
    return ok(
        path=str(written),
        size_kb=round(written.stat().st_size / 1024, 1),
        bone_frames=len(motion.bone_frames),
        morph_frames=len(motion.morph_frames),
        max_frame=motion.max_frame,
    )


# ---------------------------------------------------------------------------
# Keyframe primitives
# ---------------------------------------------------------------------------


@tool_result
def add_bone_keyframe(
    handle: str,
    bone: str,
    frame: int,
    *,
    position: Any = None,
    rotation_euler: Any = None,
    easing: str = "ease_in_out",
    normalize_name_first: bool = True,
    replace: bool = True,
) -> dict:
    """Add or replace one bone key.

    ``rotation_euler`` is (X, Y, Z) in **degrees**, applied in MMD's YXZ order.
    Degrees at the API surface is deliberate -- quaternions are an
    implementation detail the LLM should not have to reason about.
    """

    motion = get_motion(handle)
    name = bone
    renamed = None
    if normalize_name_first:
        canonical = bn.normalize_bone_name(bone)
        if canonical and canonical != bone:
            renamed, name = bone, canonical

    frame_obj = motion_builder.make_bone_frame(
        name,
        int(frame),
        position=as_vec3(position),
        rotation_euler=as_vec3(rotation_euler) if rotation_euler is not None else None,
        easing=easing,
    )
    motion.add_bone_frame(frame_obj, replace=replace)

    payload = ok(
        handle=handle,
        bone=name,
        frame=int(frame),
        total_bone_frames=len(motion.bone_frames),
        max_frame=motion.max_frame,
    )
    if renamed:
        payload["renamed_from"] = renamed
        payload["note"] = f"{renamed!r} was mapped to the standard MMD name {name!r}"
    return payload


@tool_result
def add_morph_keyframe(
    handle: str,
    morph: str,
    frame: int,
    weight: float,
    *,
    clamp_exclusive: bool = True,
    replace: bool = True,
) -> dict:
    """Add a morph key, optionally clamping its exclusive group to total 1.0.

    The clamp is the spec's face-mesh-tearing guard: あ+い+お at full strength
    physically cannot coexist and produces visible geometry damage.
    """

    from ..audio_sync.lip_sync import clamp_exclusive_morphs

    motion = get_motion(handle)
    name = bn.normalize_morph_name(morph) or morph
    weight = float(weight)

    notes: list[str] = []
    if clamp_exclusive:
        group = bn.morph_group_of(name)
        if group:
            same_frame = {
                f.name: f.weight
                for f in motion.morph_frames
                if f.frame == int(frame) and bn.morph_group_of(f.name) == group
            }
            same_frame[name] = weight
            clamped = clamp_exclusive_morphs(same_frame)
            if abs(clamped.get(name, weight) - weight) > 1e-6:
                notes.append(
                    f"weight reduced {weight:.3f} -> {clamped[name]:.3f} so group "
                    f"{group!r} totals <= 1.0"
                )
            for other, w in clamped.items():
                motion.add_morph_frame(
                    MorphFrame(name=other, frame=int(frame), weight=w), replace=True
                )
            return ok(
                handle=handle, morph=name, frame=int(frame),
                weight=round(clamped[name], 5), group=group, notes=notes,
                total_morph_frames=len(motion.morph_frames),
            )

    motion.add_morph_frame(
        MorphFrame(name=name, frame=int(frame), weight=weight), replace=replace
    )
    return ok(
        handle=handle, morph=name, frame=int(frame), weight=weight,
        total_morph_frames=len(motion.morph_frames), notes=notes,
    )


@tool_result
def set_interpolation(
    handle: str,
    bone: str,
    frame: int,
    *,
    easing: str | None = None,
    bezier: Any = None,
    channel: str = "all",
) -> dict:
    """Set the Bezier handles on one bone key.

    ``bezier`` is ``[x1, y1, x2, y2]`` in MMD's 0..127 integer domain -- exactly
    what the MMD interpolation graph shows.  ``channel`` is ``x``, ``y``, ``z``,
    ``rotation`` or ``all``.
    """

    motion = get_motion(handle)
    name = bn.normalize_bone_name(bone) or bone
    target = next(
        (f for f in motion.bone_frames if f.name == name and f.frame == int(frame)), None
    )
    if target is None:
        raise ToolError(
            f"no key for bone {name!r} at frame {frame}",
            hint="Add the key with add_bone_keyframe() first.",
            available_frames=[f.frame for f in motion.frames_for_bone(name)][:50],
        )

    if bezier is not None:
        vals = as_int_list(bezier)
        if len(vals) != 4:
            raise ToolError("bezier must be [x1, y1, x2, y2]")
        x1, y1, x2, y2 = vals
    elif easing:
        x1, y1, x2, y2 = math_3d.easing_preset(easing)
    else:
        raise ToolError(
            "provide either easing= or bezier=",
            hint=f"Easing presets: {', '.join(sorted(math_3d.EASING_PRESETS))}",
        )

    channels = {"x": [0], "y": [1], "z": [2], "rotation": [3], "rot": [3],
                "all": [0, 1, 2, 3]}.get(channel.lower())
    if channels is None:
        raise ToolError("channel must be x, y, z, rotation or all")

    for c in channels:
        target.set_bezier(c, x1, y1, x2, y2)

    return ok(
        handle=handle, bone=name, frame=int(frame),
        bezier=[x1, y1, x2, y2], channels=channel,
        note="Values are in MMD's 0-127 interpolation-graph domain.",
    )


@tool_result
def delete_keyframes(
    handle: str,
    *,
    bones: Any = None,
    morphs: Any = None,
    frame_start: int | None = None,
    frame_end: int | None = None,
) -> dict:
    """Delete keys by bone/morph name and/or frame range."""

    motion = get_motion(handle)
    bone_set = set(bones) if isinstance(bones, (list, tuple, set)) else ({bones} if bones else None)
    morph_set = set(morphs) if isinstance(morphs, (list, tuple, set)) else ({morphs} if morphs else None)
    if bone_set:
        bone_set = {bn.normalize_bone_name(b) or b for b in bone_set}

    def in_range(f: int) -> bool:
        if frame_start is not None and f < frame_start:
            return False
        if frame_end is not None and f > frame_end:
            return False
        return True

    before_b, before_m = len(motion.bone_frames), len(motion.morph_frames)

    if bone_set is None and morph_set is None:
        if frame_start is None and frame_end is None:
            raise ToolError(
                "refusing to delete everything",
                hint="Pass bones=, morphs= or a frame range.",
            )
        motion.bone_frames = [f for f in motion.bone_frames if not in_range(f.frame)]
        motion.morph_frames = [f for f in motion.morph_frames if not in_range(f.frame)]
    else:
        if bone_set:
            motion.bone_frames = [
                f for f in motion.bone_frames
                if not (f.name in bone_set and in_range(f.frame))
            ]
        if morph_set:
            motion.morph_frames = [
                f for f in motion.morph_frames
                if not (f.name in morph_set and in_range(f.frame))
            ]

    return ok(
        handle=handle,
        bone_frames_deleted=before_b - len(motion.bone_frames),
        morph_frames_deleted=before_m - len(motion.morph_frames),
        remaining_bone_frames=len(motion.bone_frames),
        remaining_morph_frames=len(motion.morph_frames),
    )


@tool_result
def shift_frames(handle: str, delta: int) -> dict:
    """Shift every key by ``delta`` frames (negative moves earlier, clamped at 0)."""

    motion = get_motion(handle)
    motion.shift(int(delta))
    return ok(handle=handle, delta=int(delta), max_frame=motion.max_frame)


@tool_result
def filter_bones(handle: str, group_or_bones: Any, *, keep: bool = True, into_new_handle: bool = True) -> dict:
    """Keep or drop a bone group.  Groups: see ``list_standard_bones()``."""

    motion = get_motion(handle)
    if isinstance(group_or_bones, str):
        result = motion_builder.apply_bone_filter(motion, group_or_bones, keep=keep)
        resolved_names = bn.resolve_bone_group(group_or_bones)
    else:
        names = [bn.normalize_bone_name(b) or b for b in group_or_bones]
        result = motion.filter_bones(names, keep=keep)
        resolved_names = names

    new_handle = _store(result) if into_new_handle else _store(result, handle)
    return ok(
        handle=new_handle,
        source_handle=handle,
        kept=keep,
        matched_bones=sorted(set(result.bone_names)),
        filter_covered=len(resolved_names),
        bone_frames=len(result.bone_frames),
    )


# ---------------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------------


@tool_result
def mirror_bone_names(names: Sequence[str]) -> dict:
    """Map left/right bone names to their mirror counterparts."""

    return ok(mapping={n: bn.mirror_bone_name(n) for n in names})


@tool_result
def list_easing_presets() -> dict:
    """List easing presets with their Bezier control points."""

    return ok(
        presets={k: list(v) for k, v in sorted(math_3d.EASING_PRESETS.items())},
        note="Control points are in MMD's 0-127 domain: [x1, y1, x2, y2].",
    )


@tool_result
def list_standard_bones(*, group: str | None = None) -> dict:
    """List MMD standard bone names, optionally for one body group."""

    if group:
        return ok(group=group, bones=bn.resolve_bone_group(group))
    return ok(
        bones=sorted(set(bn.STANDARD_BONES.values())),
        groups={k: len(v) for k, v in sorted(bn.BODY_GROUPS.items())},
        morph_groups={k: v for k, v in sorted(bn.EXCLUSIVE_MORPH_GROUPS.items())},
        emotions=sorted(bn.EMOTION_MORPHS),
    )


@tool_result
def normalize_name(name: str, *, kind: str = "bone") -> dict:
    """Map a non-standard bone/morph name (VRoid, Biped, English) to MMD standard."""

    if kind == "morph":
        canonical = bn.normalize_morph_name(name)
        return ok(input=name, canonical=canonical, group=bn.morph_group_of(canonical or name))
    canonical = bn.normalize_bone_name(name)
    return ok(
        input=name,
        canonical=canonical,
        is_standard=bn.is_standard_bone(name),
        mirror=bn.mirror_bone_name(canonical or name),
    )


# ---------------------------------------------------------------------------
# IK / gaze / pose checking
# ---------------------------------------------------------------------------


@tool_result
def solve_ik_chain(
    bone_positions: dict[str, Any],
    target: Any,
    *,
    method: str = "ccd",
    pole: Any = None,
    max_iterations: int = 32,
) -> dict:
    """Solve an IK chain and return per-bone rotations in degrees.

    ``bone_positions`` is an ordered ``{bone_name: [x,y,z]}`` from root to end
    effector -- read them from the model with ``read_model()``.
    """

    if len(bone_positions) < 2:
        raise ToolError("need at least 2 bones in the chain")

    positions = {k: as_vec3(v) for k, v in bone_positions.items()}
    tgt = as_vec3(target)

    if method == "two_bone" or len(positions) == 3:
        names = list(positions)
        result = ik_solver.solve_two_bone(
            positions[names[0]], positions[names[1]], positions[names[2]], tgt,
            pole=as_vec3(pole) if pole is not None else None,
            root_name=names[0], mid_name=names[1],
        )
    else:
        chain = ik_solver.build_chain(positions)
        result = ik_solver.solve_ccd(chain, tgt, max_iterations=int(max_iterations))

    payload = result.to_dict()
    payload["rotations_euler_deg"] = {
        name: [round(v, 3) for v in quat_to_euler(q)] for name, q in result.rotations.items()
    }
    return ok(**payload)


@tool_result
def compute_gaze(
    eye_position: Any,
    target: Any,
    *,
    forward: Any = None,
    eye_ratio: float = 0.70,
    head_ratio: float = 0.20,
    neck_ratio: float = 0.10,
) -> dict:
    """Distribute a gaze across 両目 / 頭 / 首.

    Defaults are the spec's golden ratio (70/20/10).  Turning the whole head
    for a small glance is the single most common tell of machine-made MMD.
    """

    total = eye_ratio + head_ratio + neck_ratio
    if total <= 0:
        raise ToolError("gaze ratios must sum to a positive number")
    distribution = {
        "両目": eye_ratio / total,
        "頭": head_ratio / total,
        "首": neck_ratio / total,
    }
    rotations = ik_solver.solve_gaze(
        as_vec3(eye_position),
        as_vec3(target),
        forward=as_vec3(forward, default=(0.0, 0.0, 1.0)),
        distribution=distribution,
    )
    return ok(
        rotations_euler_deg={
            name: [round(v, 3) for v in quat_to_euler(q)] for name, q in rotations.items()
        },
        distribution={k: round(v, 4) for k, v in distribution.items()},
    )


@tool_result
def check_pose(
    bone_positions: dict[str, Any],
    *,
    frame: int = 0,
    ground_y: float = 0.0,
) -> dict:
    """Detect self-penetration, floor clipping and hyperextension in one pose.

    Returns a *proposal*.  Nothing is applied -- MMD's Bullet physics stays
    authoritative unless the user explicitly approves a fix (spec 4.4).
    """

    positions = {k: as_vec3(v) for k, v in bone_positions.items()}
    issues = collision.analyze_frame(positions, frame=int(frame), ground_y=float(ground_y))
    corrections = collision.propose_corrections(issues)
    plan = collision.CorrectionPlan(issues=issues, corrections=corrections, frames_checked=1)
    payload = plan.to_dict()
    payload["human_summary"] = plan.human_summary()
    payload["requires_user_approval"] = bool(corrections)
    return ok(**payload)


# ---------------------------------------------------------------------------
# Lighting / effects / environment
# ---------------------------------------------------------------------------


@tool_result
def set_light(
    handle: str | None = None,
    *,
    frame: int = 0,
    preset: str | None = None,
    color: Any = None,
    direction: Any = None,
    intensity: float = 1.0,
) -> dict:
    """Add one light key to a camera/light motion (creating one if needed)."""

    if handle is None:
        motion = VmdMotion(model_name="カメラ・照明")
        handle = _store(motion, _new_handle("light"))
    else:
        motion = get_motion(handle)

    frame_obj = lighting.make_light_frame(
        int(frame),
        preset,
        color=as_vec3(color) if color is not None else None,
        direction=as_vec3(direction) if direction is not None else None,
        intensity=float(intensity),
    )
    lighting.merge_lighting_into(motion, [frame_obj])
    return ok(
        handle=handle,
        frame=int(frame),
        color=[round(c, 4) for c in frame_obj.color],
        direction=[round(d, 4) for d in frame_obj.direction],
        total_light_frames=len(motion.light_frames),
    )


@tool_result
def add_light_keyframes(
    start_frame: int,
    end_frame: int,
    *,
    gradient: str = "sunset",
    steps: int = 12,
    easing: str = "ease_in_out",
    intensity: float = 1.0,
    handle: str | None = None,
) -> dict:
    """Sample a lighting gradient (sunset, live_rainbow, fade_in, ...) into keys."""

    frames = lighting.build_light_gradient(
        int(start_frame), int(end_frame),
        preset=gradient, steps=int(steps), easing=easing, intensity=float(intensity),
    )
    if handle is None:
        motion = lighting.lighting_to_motion(frames)
        handle = _store(motion, _new_handle("light"))
    else:
        motion = get_motion(handle)
        lighting.merge_lighting_into(motion, frames)

    return ok(
        handle=handle,
        gradient=gradient,
        keys=[{"frame": f.frame, "color": [round(c, 3) for c in f.color]} for f in frames],
        total_light_frames=len(motion.light_frames),
        available_gradients=sorted(lighting.GRADIENT_PRESETS),
    )


@tool_result
def assign_mme_effect(
    presets: Any,
    *,
    overrides: dict[str, dict[str, float]] | None = None,
    target: str = "scene",
) -> dict:
    """Build an MME effect plan (AutoLuminous, Ray-MMD, Diffusion, ...).

    Returns a checklist, not an applied change: MME state lives in .emm and .fx
    files owned by the effect author, so the user or the GUI layer applies it.
    """

    names = [presets] if isinstance(presets, str) else list(presets)
    plan = lighting.build_effect_plan(names, overrides=overrides, target=target)
    payload = plan.to_dict()
    payload["human_summary"] = plan.human_summary()
    payload["available_presets"] = sorted(lighting.MME_PRESETS)
    return ok(**payload)


@tool_result
def set_environment(
    start_frame: int,
    end_frame: int,
    *,
    scenario: str = "outdoor_breeze",
) -> dict:
    """Build a wind + gravity timeline plan (outdoor_breeze, storm, underwater, space)."""

    plan = lighting.build_environment_plan(int(start_frame), int(end_frame), scenario=scenario)
    payload = plan.to_dict()
    payload["scenario"] = scenario
    payload["gravity_presets"] = sorted(lighting.GRAVITY_PRESETS)
    return ok(**payload)


@tool_result
def register_external_parent(links: Sequence[dict]) -> dict:
    """Validate 外部親 registrations and return an ordered checklist.

    Each link: ``{"frame":..,"child_model":..,"child_bone":..,"parent_model":..,
    "parent_bone":..}``.  Omit ``parent_model`` to release back to world space.
    """

    from ..core.scene import ExternalParentLink, build_external_parent_plan

    parsed = [
        ExternalParentLink(
            frame=int(link["frame"]),
            child_model=str(link["child_model"]),
            child_bone=str(link.get("child_bone", "全ての親")),
            parent_model=link.get("parent_model"),
            parent_bone=link.get("parent_bone"),
            reason=str(link.get("reason", "")),
        )
        for link in links
    ]
    plan = build_external_parent_plan(parsed)
    payload = plan.to_dict()
    payload["human_summary"] = plan.human_summary()
    return ok(**payload)


# ---------------------------------------------------------------------------
# Project patching
# ---------------------------------------------------------------------------


@tool_result
def update_project(
    path: str,
    *,
    output_size: Any = None,
    model_path_replacements: dict[str, str] | None = None,
    approval_token: str | None = None,
) -> dict:
    """Patch a .pmm in place (output size, model paths).  **Requires approval.**

    Only length-preserving byte patches are performed and a timestamped backup
    is always written first.  Structural changes (adding a model, changing the
    frame count) are not attempted -- the .pmm layout is undocumented and
    data-dependent, so a full re-serialize is a known way to corrupt projects.
    Do those in MMD's own UI.
    """

    resolved = resolve_input_path(path, kind="project")
    size = None
    if output_size is not None:
        vals = as_int_list(output_size)
        if len(vals) != 2:
            raise ToolError("output_size must be [width, height]")
        size = (vals[0], vals[1])

    if size is None and not model_path_replacements:
        raise ToolError(
            "nothing to change",
            hint="Pass output_size=[w,h] and/or model_path_replacements={old: new}.",
        )

    changes = []
    if size:
        changes.append(f"output size -> {size[0]}x{size[1]}")
    if model_path_replacements:
        changes.append(f"{len(model_path_replacements)} model path(s) rewritten")

    get_approval_manager().guard(
        "project_update",
        summary=f"Patch {resolved.name}: " + "; ".join(changes),
        approval_token=approval_token,
        path=str(resolved),
        changes=changes,
        backup="a timestamped .bak is written first",
    )

    result = patch_pmm(
        resolved,
        output_size=size,
        model_path_replacements=model_path_replacements,
        make_backup=True,
    )
    return ok(**result)


@tool_result
def convert_euler_quaternion(
    *,
    euler_deg: Any = None,
    quaternion: Any = None,
) -> dict:
    """Convert between MMD YXZ Euler degrees and an (x,y,z,w) quaternion."""

    if euler_deg is not None:
        x, y, z = as_vec3(euler_deg)
        q = quat_from_euler(x, y, z)
        return ok(euler_deg=[x, y, z], quaternion=[round(v, 6) for v in q], order="YXZ")
    if quaternion is not None:
        vals = list(quaternion)
        if len(vals) != 4:
            raise ToolError("quaternion must be [x, y, z, w]")
        e = quat_to_euler(tuple(float(v) for v in vals))  # type: ignore[arg-type]
        return ok(quaternion=vals, euler_deg=[round(v, 4) for v in e], order="YXZ")
    raise ToolError("pass either euler_deg= or quaternion=")


# Registry consumed by main.py.  Keeping it explicit (rather than scanning the
# module) means a typo shows up as a missing tool at import time, not silently.
LOW_LEVEL_TOOLS: dict[str, Any] = {
    "read_motion": read_motion,
    "read_model": read_model,
    "read_project": read_project,
    "save_motion": save_motion,
    "add_bone_keyframe": add_bone_keyframe,
    "add_morph_keyframe": add_morph_keyframe,
    "set_interpolation": set_interpolation,
    "delete_keyframes": delete_keyframes,
    "shift_frames": shift_frames,
    "filter_bones": filter_bones,
    "mirror_bone_names": mirror_bone_names,
    "list_easing_presets": list_easing_presets,
    "list_standard_bones": list_standard_bones,
    "normalize_name": normalize_name,
    "solve_ik_chain": solve_ik_chain,
    "compute_gaze": compute_gaze,
    "check_pose": check_pose,
    "set_light": set_light,
    "add_light_keyframes": add_light_keyframes,
    "assign_mme_effect": assign_mme_effect,
    "set_environment": set_environment,
    "register_external_parent": register_external_parent,
    "update_project": update_project,
    "convert_euler_quaternion": convert_euler_quaternion,
}
