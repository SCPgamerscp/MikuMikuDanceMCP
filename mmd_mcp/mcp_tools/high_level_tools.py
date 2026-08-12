"""High-level MCP tools: one natural-language intent per call.

This is the layer the LLM should reach for first.  "Make Miku wave and say
hello, happily" is one call to :func:`produce_script`, not forty calls to
``add_bone_keyframe``.

Each tool composes the core modules and returns a motion *handle* plus a
summary, so the LLM can inspect and refine before the (approval-gated) save.
The split matters: generating is free and reversible, writing to disk is not.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ..audio_sync import bpm_analyzer, lip_sync
from ..config import get_config
from ..core import camera, collision, lighting, motion_builder, render, retarget, scene
from ..core import bone_names as bn
from ..parsers.pmx_parser import read_pmx
from ..parsers.vmd_parser import VmdMotion, read_vmd
from ._common import (
    ToolError,
    as_int_list,
    as_vec3,
    ok,
    progress,
    resolve_input_path,
    resolve_output_path,
    run_plugin_filter,
    tool_result,
)
from .low_level_tools import get_motion, put_motion

__all__ = [
    "generate_motion",
    "generate_gesture_sequence",
    "produce_script",
    "generate_lipsync",
    "generate_camera_work",
    "generate_lighting",
    "retarget_to_model",
    "combine_motions",
    "cleanup_motion",
    "analyze_music",
    "sync_motion_to_music",
    "stage_scene",
    "produce_pv",
    "render_video",
    "check_motion_quality",
    "HIGH_LEVEL_TOOLS",
]


def _summary(motion: VmdMotion, handle: str, **extra: Any) -> dict:
    payload = ok(handle=handle, **motion.summary())
    payload.update(extra)
    return payload


# ---------------------------------------------------------------------------
# Motion generation
# ---------------------------------------------------------------------------


@tool_result
def generate_motion(
    description: str,
    *,
    start_frame: int = 0,
    duration_frames: int | None = None,
    model_name: str = "",
    add_breathing: bool = True,
    add_idle_sway: bool = True,
    seed: int | None = None,
) -> dict:
    """Generate a motion from a short natural-language description.

    Hybrid synthesis per spec 4.1: recognised gestures come from the builder
    library (fast, known-good), anything else is assembled procedurally from the
    pose library.  Breathing and a slow idle sway are layered on by default --
    without them a generated motion reads as a mannequin between keyframes.
    """

    text = description.strip().lower()
    if not text:
        raise ToolError("description is empty", hint="Try 'wave', 'bow deeply', 'nod twice'.")

    # Which library gestures does the description mention?
    matched: list[str] = []
    for name in motion_builder.GESTURE_BUILDERS:
        if name.replace("_", " ") in text or name in text:
            matched.append(name)
    if not matched:
        for pose_name in motion_builder.POSE_LIBRARY:
            if pose_name.replace("_", " ") in text or pose_name in text:
                matched.append(pose_name)

    if not matched:
        raise ToolError(
            f"could not interpret {description!r}",
            hint="Call list_capabilities() for the gesture and pose vocabulary.",
            gestures=sorted(motion_builder.GESTURE_BUILDERS),
            poses=sorted(motion_builder.POSE_LIBRARY),
        )

    progress("モーション生成中", 0.2, ", ".join(matched))

    # Intensity / repetition modifiers the description may carry.
    deep = any(w in text for w in ("deep", "deeply", "big", "large", "深"))
    quick = any(w in text for w in ("quick", "fast", "short", "速"))
    times = 3 if "three" in text or "3" in text else (2 if "twice" in text else None)

    clips: list[VmdMotion] = []
    for name in matched:
        kwargs: dict[str, Any] = {"model_name": model_name}
        if name == "bow":
            kwargs["depth"] = "deep" if deep else "shallow"
        if name in {"nod", "head_shake", "wave"} and times:
            kwargs["times" if name != "wave" else "cycles"] = times
        if quick:
            if name == "wave":
                kwargs["cycle_frames"] = 8
            elif name in {"nod", "head_shake"}:
                kwargs["speed_frames"] = 5
        try:
            clips.append(motion_builder.build_gesture(name, **kwargs))
        except TypeError:
            clips.append(motion_builder.build_gesture(name, model_name=model_name))

    motion = clips[0] if len(clips) == 1 else motion_builder.concatenate_motions(clips)

    total = duration_frames or motion.max_frame or 60
    progress("モーション生成中", 0.6, "layering breath and sway")

    if add_breathing:
        motion = motion_builder.additive_layer(
            motion, motion_builder.build_breathing(total, model_name=model_name), weight=0.6
        )
    if add_idle_sway:
        motion = motion_builder.additive_layer(
            motion,
            motion_builder.build_idle_sway(total, model_name=model_name, seed=seed),
            weight=0.5,
        )
    if start_frame:
        motion.shift(int(start_frame))

    motion = run_plugin_filter("on_pose_built", motion, {"description": description})
    handle = put_motion(motion)
    progress("モーション生成中", 1.0, "done")

    return _summary(
        motion, handle,
        matched_gestures=matched,
        layered={"breathing": add_breathing, "idle_sway": add_idle_sway},
        next_step="Refine with add_bone_keyframe(), then save_motion(handle, path).",
    )


@tool_result
def generate_gesture_sequence(
    steps: Sequence[dict],
    *,
    model_name: str = "",
    transition_frames: int = 15,
    return_to_rest: bool = True,
) -> dict:
    """Chain poses into a timed sequence.

    Each step: ``{"pose": "wave_up", "frame": 30, "easing": "ease_out",
    "hold_frames": 10}``.  Every bone touched by *any* step gets keyed at
    *every* step, which is what stops limbs drifting between poses.
    """

    if not steps:
        raise ToolError("steps is empty")

    parsed: list[motion_builder.MotionStep] = []
    for i, step in enumerate(steps):
        pose_name = step.get("pose") or step.get("name")
        if not pose_name:
            raise ToolError(f"step {i} has no 'pose'", hint="Each step needs a pose name.")
        pose = motion_builder.POSE_LIBRARY.get(str(pose_name))
        if pose is None:
            raise ToolError(
                f"unknown pose {pose_name!r}",
                hint="Call list_capabilities() for available poses.",
                poses=sorted(motion_builder.POSE_LIBRARY),
            )
        parsed.append(
            motion_builder.MotionStep(
                pose=pose,
                frame=int(step.get("frame", i * transition_frames)),
                easing=str(step.get("easing", "ease_in_out")),
                hold_frames=int(step.get("hold_frames", 0)),
            )
        )

    motion = motion_builder.build_procedural_motion(
        parsed, model_name=model_name, return_to_rest=return_to_rest
    )
    handle = put_motion(motion)
    return _summary(motion, handle, steps=len(parsed))


# ---------------------------------------------------------------------------
# Script / dialogue production (spec 4.2)
# ---------------------------------------------------------------------------


@tool_result
def produce_script(
    lines: Sequence[dict],
    *,
    fps: int = 30,
    model_name: str = "",
    add_blinks: bool = True,
    add_gestures: bool = True,
    seed: int | None = None,
) -> dict:
    """Turn a dialogue script into lip-sync + expression + gestures in one call.

    Each line: ``{"text": "こんにちは", "start_sec": 0.0, "end_sec": 1.4,
    "emotion": "joy 80% + surprise 20%", "gesture": "wave", "speaker": "ミク"}``

    ``end_sec`` may be omitted and is estimated from character count.  Emotions
    accept either a preset name or a percentage mix; the mix is converted to
    morph weights and clamped so no exclusive group exceeds 1.0.
    """

    if not lines:
        raise ToolError("lines is empty")

    parsed: list[lip_sync.ScriptLine] = []
    for i, raw in enumerate(lines):
        text = str(raw.get("text", "")).strip()
        if not text:
            raise ToolError(f"line {i} has no text")
        start = raw.get("start_sec")
        if start is None:
            start = parsed[-1].resolved_end() if parsed else 0.0
        parsed.append(
            lip_sync.ScriptLine(
                text=text,
                start_sec=float(start),
                end_sec=None if raw.get("end_sec") is None else float(raw["end_sec"]),
                emotion=str(raw.get("emotion", "neutral")),
                gesture=raw.get("gesture"),
                speaker=str(raw.get("speaker", "")),
            )
        )

    progress("スクリプト解析中", 0.3, f"{len(parsed)} line(s)")
    result = lip_sync.produce_from_script(
        parsed, fps=fps, model_name=model_name,
        add_blinks=add_blinks, add_gestures=add_gestures, blink_seed=seed,
    )
    progress("スクリプト解析中", 1.0, "done")

    handle = put_motion(result.motion)
    payload = _summary(result.motion, handle, **result.to_dict())
    payload["lines"] = [
        {
            "text": ln.text,
            "start_sec": round(ln.start_sec, 3),
            "end_sec": round(ln.resolved_end(), 3),
            "emotion_mix": {k: round(v, 3) for k, v in ln.emotion_mix().items()},
            "gesture": ln.gesture,
        }
        for ln in parsed
    ]
    return payload


@tool_result
def generate_lipsync(
    *,
    text: str | None = None,
    audio_path: str | None = None,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    fps: int = 30,
    max_open: float = 0.9,
    add_blinks: bool = True,
    model_name: str = "",
) -> dict:
    """Lip-sync from text (timing estimated) or from a WAV (formant analysis)."""

    if not text and not audio_path:
        raise ToolError("pass text= or audio_path=")

    if audio_path:
        resolved = resolve_input_path(audio_path, kind="audio")
        progress("音声解析中", 0.3, Path(resolved).name)
        phonemes = lip_sync.audio_to_phonemes(resolved)
        source = f"audio:{Path(resolved).name}"
    else:
        vowels = lip_sync.text_to_vowels(str(text))
        end = end_sec if end_sec is not None else (
            start_sec + lip_sync.estimate_speech_duration(str(text))
        )
        phonemes = lip_sync.vowels_to_phonemes(vowels, float(start_sec), float(end))
        source = "text"

    if not phonemes:
        raise ToolError(
            "no phonemes detected",
            hint="For audio, check the file is speech and not silence; for text, use kana.",
        )

    frames = lip_sync.phonemes_to_morph_frames(
        phonemes, fps=fps, frame_offset=int(round(start_sec * fps)) if audio_path else 0,
        max_open=float(max_open),
    )
    motion = VmdMotion(model_name=model_name)
    motion.morph_frames.extend(frames)

    if add_blinks:
        total = motion.max_frame or 60
        motion.morph_frames.extend(
            lip_sync.generate_blink_frames(total, fps=fps)
        )
    motion.sort()
    clamped = lip_sync.enforce_morph_limits(motion)

    handle = put_motion(motion)
    return _summary(
        motion, handle,
        source=source,
        phoneme_count=len(phonemes),
        vowels="".join(p.vowel for p in phonemes),
        clamped_frames=clamped,
    )


# ---------------------------------------------------------------------------
# Camera / lighting
# ---------------------------------------------------------------------------


@tool_result
def generate_camera_work(
    total_frames: int,
    *,
    style: str = "pv",
    look_at: Any = None,
    cut_points: Any = None,
    audio_path: str | None = None,
    orbit: bool = True,
    seed: int | None = None,
) -> dict:
    """Generate a cut-based camera VMD.

    Pass ``audio_path`` and the cuts land on musical downbeats, which is the
    difference between camera work that feels edited and camera work that feels
    like a metronome.
    """

    # A non-positive length is always a mistake upstream, and without this check
    # it is an *invisible* one: build_camera_sequence happily returns a motion
    # with zero camera keys, the tool reports ok=true, and the LLM proceeds to
    # save a camera VMD that does nothing when loaded into MMD.  Sibling
    # generators (generate_lighting) already reject a zero-length span, so
    # accepting it here would also make the layer inconsistent.
    if int(total_frames) <= 0:
        raise ToolError(
            f"total_frames must be positive, got {int(total_frames)}",
            hint=(
                "Pass the length of the shot in frames (30 frames = 1 second at "
                "the MMD default). For a song, read its length with analyze_music() "
                "and use the frame count it reports."
            ),
        )

    cuts = as_int_list(cut_points) if cut_points is not None else None
    beat_info = None
    if audio_path and not cuts:
        resolved = resolve_input_path(audio_path, kind="audio")
        progress("音楽解析中", 0.2, Path(resolved).name)
        beatmap = bpm_analyzer.analyze_audio(resolved)
        cuts = beatmap.downbeat_frames
        beat_info = {"bpm": round(beatmap.bpm, 2), "backend": beatmap.backend,
                     "downbeats": len(cuts)}

    progress("カメラ生成中", 0.6, style)
    motion = camera.build_camera_sequence(
        int(total_frames),
        style=style,
        look_at=as_vec3(look_at, default=(0.0, 10.0, 0.0)),
        cut_points=cuts,
        orbit=orbit,
        seed=seed,
    )
    handle = put_motion(motion)
    payload = _summary(
        motion, handle,
        style=style,
        cuts=len(cuts) if cuts else None,
        available_styles=sorted(camera.SEQUENCE_STYLES),
    )
    if beat_info:
        payload["music"] = beat_info
    return payload


@tool_result
def generate_lighting(
    start_frame: int,
    end_frame: int,
    *,
    gradient: str = "sunset",
    steps: int = 12,
    mme_presets: Any = None,
    environment: str | None = None,
    audio_path: str | None = None,
    live_palette: Any = None,
) -> dict:
    """Generate lighting keys plus optional MME and environment plans.

    With ``live_palette`` and an ``audio_path``, colour changes land on the beat
    for concert-style lighting.
    """

    if live_palette:
        beat_frames = None
        if audio_path:
            resolved = resolve_input_path(audio_path, kind="audio")
            beatmap = bpm_analyzer.analyze_audio(resolved)
            beat_frames = beatmap.beat_frames
        palette = [live_palette] if isinstance(live_palette, str) else list(live_palette)
        light_frames = lighting.build_live_lighting(
            int(end_frame) - int(start_frame), beat_frames=beat_frames,
            palette=palette, start_frame=int(start_frame),
        )
        mode = "live"
    else:
        light_frames = lighting.build_light_gradient(
            int(start_frame), int(end_frame), preset=gradient, steps=int(steps)
        )
        mode = f"gradient:{gradient}"

    motion = lighting.lighting_to_motion(
        light_frames,
        self_shadow_frames=lighting.build_self_shadow_track(int(start_frame), int(end_frame)),
    )
    handle = put_motion(motion)

    payload = _summary(motion, handle, mode=mode, light_keys=len(light_frames))

    if mme_presets:
        names = [mme_presets] if isinstance(mme_presets, str) else list(mme_presets)
        plan = lighting.build_effect_plan(names)
        payload["mme_plan"] = plan.to_dict()
        payload["mme_plan"]["human_summary"] = plan.human_summary()
    if environment:
        env = lighting.build_environment_plan(
            int(start_frame), int(end_frame), scenario=environment
        )
        payload["environment_plan"] = env.to_dict()
    return payload


# ---------------------------------------------------------------------------
# Retargeting / combining / cleanup
# ---------------------------------------------------------------------------


@tool_result
def retarget_to_model(
    motion: str,
    target_model: str,
    *,
    source_model: str | None = None,
    scale_translations: bool = True,
    apply_rest_offsets: bool = True,
    keep_unmapped: bool = False,
) -> dict:
    """Retarget a motion onto a different model, auto-scaling for proportions.

    ``motion`` may be a handle or a file path.  Bone mapping uses the alias
    table first, then geometric skeleton matching for non-standard rigs.
    """

    if motion in _open_handles():
        src = get_motion(motion)
    else:
        src = read_vmd(resolve_input_path(motion, kind="motion"))

    progress("リターゲット中", 0.2, "reading models")
    target = read_pmx(resolve_input_path(target_model, kind="model"), bones_only=True)
    source = (
        read_pmx(resolve_input_path(source_model, kind="model"), bones_only=True)
        if source_model else None
    )
    if source is None:
        raise ToolError(
            "source_model is required",
            hint=(
                "Retargeting needs both skeletons to compare bone lengths and rest pose. "
                "Pass the .pmx the motion was authored for."
            ),
        )

    progress("リターゲット中", 0.6, "solving scale and offsets")
    result, report = retarget.retarget_motion(
        src, source, target,
        scale_translations=scale_translations,
        apply_rest_offsets=apply_rest_offsets,
        keep_unmapped=keep_unmapped,
    )
    handle = put_motion(result)
    progress("リターゲット中", 1.0, "done")
    return _summary(result, handle, **report.to_dict())


@tool_result
def combine_motions(
    handles: Sequence[str],
    *,
    method: str = "concatenate",
    weight: float = 0.5,
    transition_frames: int = 15,
    bones: Any = None,
) -> dict:
    """Combine motions by ``concatenate``, ``blend`` or ``additive``."""

    if len(handles) < 2:
        raise ToolError("need at least 2 handles")
    motions = [get_motion(h) for h in handles]

    if method == "concatenate":
        result = motion_builder.concatenate_motions(
            motions, transition_frames=int(transition_frames)
        )
    elif method == "blend":
        result = motions[0]
        bone_list = None if bones is None else [
            bn.normalize_bone_name(b) or b for b in
            ([bones] if isinstance(bones, str) else list(bones))
        ]
        for other in motions[1:]:
            result = motion_builder.blend_motions(
                result, other, weight=float(weight), bones=bone_list
            )
    elif method == "additive":
        result = motions[0]
        for other in motions[1:]:
            result = motion_builder.additive_layer(result, other, weight=float(weight))
    else:
        raise ToolError("method must be concatenate, blend or additive")

    handle = put_motion(result)
    return _summary(result, handle, method=method, sources=list(handles))


@tool_result
def cleanup_motion(
    handle: str,
    *,
    smooth: bool = True,
    smoothing_window: int = 3,
    fix_gimbal_jumps: bool = True,
    reduce: bool = True,
    rotation_tolerance_deg: float = 0.35,
    position_tolerance: float = 0.01,
) -> dict:
    """Smooth jitter, fix gimbal-lock rotation jumps and decimate keys."""

    motion = get_motion(handle)
    reports: list[dict] = []

    if smooth:
        progress("スムージング中", 0.3)
        motion, rep = motion_builder.smooth_motion(
            motion, window=int(smoothing_window), fix_gimbal_jumps=fix_gimbal_jumps
        )
        reports.append({"stage": "smooth", **rep.to_dict()})
    if reduce:
        progress("キー削減中", 0.7)
        motion, rep = motion_builder.reduce_keys(
            motion,
            rotation_tolerance_deg=float(rotation_tolerance_deg),
            position_tolerance=float(position_tolerance),
        )
        reports.append({"stage": "reduce", **rep.to_dict()})

    new_handle = put_motion(motion)
    return _summary(motion, new_handle, source_handle=handle, reports=reports)


# ---------------------------------------------------------------------------
# Music
# ---------------------------------------------------------------------------


@tool_result
def analyze_music(audio_path: str, *, fps: int = 30, beats_per_bar: int = 4) -> dict:
    """Detect BPM, beats, downbeats and section boundaries in an audio file."""

    resolved = resolve_input_path(audio_path, kind="audio")
    progress("音楽解析中", 0.4, Path(resolved).name)
    beatmap = bpm_analyzer.analyze_audio(resolved, fps=fps, beats_per_bar=beats_per_bar)
    payload = beatmap.to_dict()
    payload["sections"] = bpm_analyzer.section_boundaries(beatmap)
    payload["accents"] = bpm_analyzer.generate_beat_accents(beatmap, limit=32)
    return ok(**payload)


@tool_result
def sync_motion_to_music(handle: str, audio_path: str, *, division: int = 1, fps: int = 30) -> dict:
    """Quantize a motion's keys onto the musical grid."""

    motion = get_motion(handle)
    resolved = resolve_input_path(audio_path, kind="audio")
    beatmap = bpm_analyzer.analyze_audio(resolved, fps=fps)

    moved = 0
    for f in motion.bone_frames:
        snapped = beatmap.nearest_beat_frame(f.frame)
        if snapped != f.frame and abs(snapped - f.frame) <= beatmap.frames_per_beat / 2:
            f.frame = snapped
            moved += 1
    motion.sort()

    new_handle = put_motion(motion)
    return _summary(
        motion, new_handle,
        source_handle=handle,
        bpm=round(beatmap.bpm, 2),
        keys_moved=moved,
        frames_per_beat=round(beatmap.frames_per_beat, 3),
    )


# ---------------------------------------------------------------------------
# Multi-character staging
# ---------------------------------------------------------------------------


@tool_result
def stage_scene(
    characters: Sequence[dict],
    *,
    formation: str = "arc",
    spacing: float = 8.0,
    center: Any = None,
    gaze_target: str | None = None,
    gaze_start: int = 0,
    gaze_end: int = 120,
) -> dict:
    """Place several characters, offset their motions and optionally set gaze.

    Each character: ``{"name": "ミク", "model_path": "...", "motion": "<handle
    or path>", "start_frame": 0}``.  Returns one handle per character.
    """

    if not characters:
        raise ToolError("characters is empty")

    names = [str(c.get("name") or f"char{i}") for i, c in enumerate(characters)]
    cast = scene.place_characters(
        names,
        style=formation,
        spacing=float(spacing),
        center=as_vec3(center),
        model_paths=[str(c.get("model_path", "")) for c in characters],
    )

    handles: dict[str, str] = {}
    for char, raw in zip(cast, characters):
        char.start_frame = int(raw.get("start_frame", 0))
        motion_ref = raw.get("motion")
        if motion_ref:
            src = (
                get_motion(motion_ref) if motion_ref in _open_handles()
                else read_vmd(resolve_input_path(str(motion_ref), kind="motion"))
            )
            placed = scene.offset_motion_to_placement(
                src, char.placement, frame_offset=char.start_frame
            )
            char.motion = placed
            handles[char.name] = put_motion(placed)

    payload = ok(
        formation=formation,
        characters=[c.to_dict() for c in cast],
        handles=handles,
        timeline=scene.align_timelines(cast),
        available_formations=sorted(scene.FORMATION_PRESETS),
    )

    if gaze_target:
        gaze = scene.build_group_gaze(cast, gaze_target, int(gaze_start), int(gaze_end))
        payload["gaze_handles"] = {
            name: put_motion(m) for name, m in gaze.items()
        }
        payload["gaze_note"] = (
            "Gaze motions are separate handles -- combine them with the body motion "
            "using combine_motions(method='additive')."
        )
    return payload


# ---------------------------------------------------------------------------
# Full PV production
# ---------------------------------------------------------------------------


@tool_result
def produce_pv(
    audio_path: str,
    *,
    model_name: str = "",
    camera_style: str = "pv",
    lighting_gradient: str = "live_rainbow",
    dance_gestures: Sequence[str] | None = None,
    mme_presets: Any = None,
    seed: int | None = None,
) -> dict:
    """One-call PV skeleton: music analysis -> body, camera and lighting motions.

    This is deliberately a *starting point*, not a finished PV.  It returns three
    handles (body / camera / lighting) that are already beat-locked to the track,
    which is the tedious part; the creative refinement is then cheap.
    """

    resolved = resolve_input_path(audio_path, kind="audio")
    progress("PV制作", 0.1, "analysing music")
    beatmap = bpm_analyzer.analyze_audio(resolved)
    total_frames = max(60, beatmap.total_frames)

    progress("PV制作", 0.3, "building body motion")
    gestures = list(dance_gestures) if dance_gestures else ["wave", "nod", "cheer", "shrug"]
    clips = []
    for i, g in enumerate(gestures):
        try:
            clips.append(motion_builder.build_gesture(g, model_name=model_name))
        except KeyError:
            continue
    if not clips:
        clips = [motion_builder.build_gesture("wave", model_name=model_name)]

    body = motion_builder.concatenate_motions(clips, transition_frames=12)
    body = motion_builder.additive_layer(
        body, motion_builder.build_breathing(total_frames, model_name=model_name), weight=0.6
    )
    body = motion_builder.additive_layer(
        body,
        motion_builder.build_idle_sway(total_frames, model_name=model_name, seed=seed),
        weight=0.5,
    )
    for f in body.bone_frames:
        f.frame = beatmap.nearest_beat_frame(f.frame)
    body.sort()

    progress("PV制作", 0.6, "building camera")
    cam = camera.build_camera_sequence(
        total_frames, style=camera_style,
        cut_points=beatmap.downbeat_frames, seed=seed,
    )

    progress("PV制作", 0.8, "building lighting")
    light_frames = lighting.build_live_lighting(
        total_frames, beat_frames=beatmap.beat_frames,
        palette=("stage_pink", "stage_cool", "stage_purple", "stage_green"),
    )
    light = lighting.lighting_to_motion(
        light_frames,
        self_shadow_frames=lighting.build_self_shadow_track(0, total_frames),
    )

    payload = ok(
        music={
            "bpm": round(beatmap.bpm, 2),
            "duration_sec": round(beatmap.duration_sec, 2),
            "backend": beatmap.backend,
            "beats": len(beatmap.beat_times),
            "downbeats": len(beatmap.downbeat_times),
        },
        total_frames=total_frames,
        body={"handle": put_motion(body), **body.summary()},
        camera={"handle": put_motion(cam), **cam.summary()},
        lighting={"handle": put_motion(light), **light.summary()},
        gestures_used=gestures,
        next_steps=[
            "Inspect each handle, refine with the low-level tools.",
            "save_motion(handle, path) for each -- three separate .vmd files.",
            "Load them in MMD (body onto the model, camera/lighting onto カメラ・照明).",
            "Render to AVI in MMD, then call render_video().",
        ],
    )
    if mme_presets:
        names = [mme_presets] if isinstance(mme_presets, str) else list(mme_presets)
        plan = lighting.build_effect_plan(names)
        payload["mme_plan"] = plan.to_dict()
    progress("PV制作", 1.0, "done")
    return payload


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@tool_result
def render_video(
    source_avi: str,
    output_path: str,
    *,
    audio_path: str | None = None,
    quality: str = "high",
    fps: int | None = None,
    resolution: str | None = None,
    approval_token: str | None = None,
) -> dict:
    """Encode an MMD AVI to MP4/HEVC with audio.  **Requires user approval.**"""

    src = resolve_input_path(source_avi)
    out = resolve_output_path(output_path, default_subdir="output", default_suffix=".mp4")
    audio = resolve_input_path(audio_path, kind="audio") if audio_path else None

    def on_progress(line: str) -> None:
        progress("動画出力中", 0.5, line)

    return render.render_pipeline(
        src, out,
        audio_path=audio,
        quality=quality,
        fps=fps,
        resolution=resolution,
        approval_token=approval_token,
        progress_callback=on_progress,
    )


@tool_result
def check_motion_quality(handle: str, *, sample_every: int = 15) -> dict:
    """Heuristic quality report: jitter, gimbal jumps, key density, gaps.

    Deliberately does *not* need a model file -- it works on the motion alone so
    the LLM can self-check before ever touching MMD.
    """

    motion = get_motion(handle)
    if not motion.bone_frames:
        raise ToolError("motion has no bone frames")

    issues: list[dict] = []
    per_bone: dict[str, int] = {}

    from ..core.math_3d import detect_rotation_jumps

    for name, frames in motion_builder.iter_bone_tracks(motion):
        per_bone[name] = len(frames)
        if len(frames) < 2:
            continue
        quats = [f.rotation for f in frames]
        jumps = detect_rotation_jumps(quats)
        if jumps:
            issues.append({
                "kind": "rotation_jump",
                "bone": name,
                "frames": [frames[i].frame for i in jumps][:20],
                "message": (
                    f"{len(jumps)} large rotation jump(s) on {name} -- likely gimbal lock. "
                    "Run cleanup_motion(fix_gimbal_jumps=True)."
                ),
            })
        gaps = [
            (frames[i].frame, frames[i + 1].frame)
            for i in range(len(frames) - 1)
            if frames[i + 1].frame - frames[i].frame > 60
        ]
        if gaps:
            issues.append({
                "kind": "sparse_keys",
                "bone": name,
                "gaps": gaps[:10],
                "message": f"{name} has gaps over 2 seconds; motion may look frozen there.",
            })

    density = len(motion.bone_frames) / max(1, motion.max_frame)
    if density > 8:
        issues.append({
            "kind": "key_bloat",
            "message": (
                f"{density:.1f} keys per frame across all bones. "
                "Run cleanup_motion(reduce=True) to decimate."
            ),
        })

    score = max(0.0, 1.0 - 0.12 * len(issues))
    return ok(
        handle=handle,
        score=round(score, 3),
        verdict="good" if score >= 0.85 else ("acceptable" if score >= 0.6 else "needs_work"),
        issue_count=len(issues),
        issues=issues,
        bone_key_counts=dict(sorted(per_bone.items(), key=lambda kv: -kv[1])[:20]),
        keys_per_frame=round(density, 3),
        max_frame=motion.max_frame,
    )


def _open_handles() -> set[str]:
    from .low_level_tools import _MOTIONS

    return set(_MOTIONS)


HIGH_LEVEL_TOOLS: dict[str, Any] = {
    "generate_motion": generate_motion,
    "generate_gesture_sequence": generate_gesture_sequence,
    "produce_script": produce_script,
    "generate_lipsync": generate_lipsync,
    "generate_camera_work": generate_camera_work,
    "generate_lighting": generate_lighting,
    "retarget_to_model": retarget_to_model,
    "combine_motions": combine_motions,
    "cleanup_motion": cleanup_motion,
    "analyze_music": analyze_music,
    "sync_motion_to_music": sync_motion_to_music,
    "stage_scene": stage_scene,
    "produce_pv": produce_pv,
    "render_video": render_video,
    "check_motion_quality": check_motion_quality,
}
