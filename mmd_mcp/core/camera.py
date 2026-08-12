"""Camera work: subject tracking plus cinematic presets.

MMD camera keys are ``(distance, position, rotation, fov)`` where *position* is
the **look-at point** and the camera itself sits *distance* units behind it
along the rotation. That indirection is why hand-authoring camera VMDs is
painful and why generating them is such a win.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from ..parsers.vmd_parser import DEFAULT_CAMERA_INTERPOLATION, CameraFrame, VmdMotion
from . import math_3d as m3
from .math_3d import Vec3


@dataclass(slots=True)
class Shot:
    """One camera setup held over a span of frames."""

    start_frame: int
    end_frame: int
    look_at: Vec3 = (0.0, 10.0, 0.0)
    distance: float = 35.0
    #: Yaw/pitch/roll in degrees. Yaw 0 == looking at the model's front.
    angles: Vec3 = (0.0, 0.0, 0.0)
    fov: int = 30
    easing: str = "ease_in_out"
    label: str = ""

    def to_camera_frame(self, frame: int) -> CameraFrame:
        pitch, yaw, roll = self.angles
        return CameraFrame(
            frame=frame,
            distance=-abs(self.distance),   # MMD stores distance as negative
            position=m3.vec3(self.look_at),
            rotation=(math.radians(pitch), math.radians(yaw), math.radians(roll)),
            interpolation=_camera_interpolation(self.easing),
            fov=int(self.fov),
            perspective=True,
        )


def _camera_interpolation(easing: str) -> tuple[int, ...]:
    """Fill all six camera channels with the same easing curve."""
    try:
        x1, y1, x2, y2 = m3.easing_preset(easing)
    except KeyError:
        return DEFAULT_CAMERA_INTERPOLATION
    # Camera interpolation is 6 channels x 4 bytes: x1, x2, y1, y2 per channel.
    return tuple([x1, x2, y1, y2] * 6)


# ---------------------------------------------------------------------------
# Cinematic presets
# ---------------------------------------------------------------------------

#: ``name -> (distance, angles, fov, description)``
SHOT_PRESETS: dict[str, tuple[float, Vec3, int, str]] = {
    "full_body":      (38.0, (3.0, 0.0, 0.0), 30, "Whole body, slight downward tilt"),
    "wide":           (60.0, (2.0, 0.0, 0.0), 32, "Wide establishing shot"),
    "medium":         (24.0, (2.0, 0.0, 0.0), 28, "Waist up"),
    "bust":           (14.0, (1.0, 0.0, 0.0), 26, "Chest and head"),
    "close_up":       (8.0, (0.0, 0.0, 0.0), 22, "Face only"),
    "extreme_close":  (4.5, (0.0, 0.0, 0.0), 20, "Eyes / detail"),
    "low_angle":      (30.0, (-15.0, 0.0, 0.0), 30, "Looking up - heroic, imposing"),
    "high_angle":     (30.0, (22.0, 0.0, 0.0), 30, "Looking down - vulnerable, cute"),
    "dutch":          (26.0, (2.0, 0.0, 12.0), 30, "Tilted horizon - unease, energy"),
    "over_shoulder":  (18.0, (5.0, 155.0, 0.0), 28, "Behind and to the side"),
    "profile_left":   (22.0, (0.0, -90.0, 0.0), 28, "Left side profile"),
    "profile_right":  (22.0, (0.0, 90.0, 0.0), 28, "Right side profile"),
    "three_quarter":  (26.0, (2.0, 35.0, 0.0), 28, "Classic 3/4 view"),
    "top_down":       (35.0, (75.0, 0.0, 0.0), 35, "Near-overhead"),
    "worm":           (20.0, (-45.0, 0.0, 0.0), 34, "Extreme low, from the floor"),
}

#: Height of the look-at point for common framings, in MMD units.
FRAMING_HEIGHT: dict[str, float] = {
    "full_body": 9.0, "wide": 9.0, "medium": 13.0, "bust": 16.0,
    "close_up": 17.5, "extreme_close": 18.0,
}


def make_shot(
    preset: str,
    start_frame: int,
    end_frame: int,
    *,
    look_at: Vec3 | None = None,
    easing: str = "ease_in_out",
) -> Shot:
    key = preset.strip().lower()
    if key not in SHOT_PRESETS:
        raise KeyError(f"Unknown shot preset '{preset}'. Available: {sorted(SHOT_PRESETS)}")
    distance, angles, fov, description = SHOT_PRESETS[key]
    target = look_at if look_at is not None else (0.0, FRAMING_HEIGHT.get(key, 11.0), 0.0)
    return Shot(
        start_frame=start_frame,
        end_frame=end_frame,
        look_at=target,
        distance=distance,
        angles=angles,
        fov=fov,
        easing=easing,
        label=f"{key}: {description}",
    )


# ---------------------------------------------------------------------------
# Sequence styles
# ---------------------------------------------------------------------------

#: Named editing rhythms. ``(shot list, cut length in frames)``
SEQUENCE_STYLES: dict[str, tuple[list[str], int]] = {
    "pv": (["wide", "full_body", "medium", "three_quarter", "close_up",
            "low_angle", "bust", "dutch"], 45),
    "live": (["wide", "low_angle", "medium", "over_shoulder", "full_body",
              "close_up", "high_angle"], 30),
    "dialogue": (["medium", "bust", "over_shoulder", "bust", "close_up",
                  "three_quarter"], 90),
    "ballad": (["wide", "medium", "close_up", "profile_left", "bust"], 120),
    "dramatic": (["extreme_close", "low_angle", "dutch", "high_angle",
                  "worm", "medium"], 36),
    "showcase": (["full_body", "three_quarter", "profile_left", "profile_right",
                  "high_angle", "close_up"], 60),
}


def build_camera_sequence(
    total_frames: int,
    *,
    style: str = "pv",
    look_at: Vec3 = (0.0, 0.0, 0.0),
    cut_frames: int | None = None,
    cut_points: Sequence[int] | None = None,
    orbit: bool = True,
    seed: int | None = None,
) -> VmdMotion:
    """Generate a full camera VMD in a named editing style.

    Pass *cut_points* (e.g. musical downbeats from
    :mod:`mmd_mcp.audio_sync.bpm_analyzer`) to cut on the beat instead of on a
    fixed interval -- that single detail is what makes generated camera work
    feel edited rather than mechanical.
    """
    import random

    key = style.strip().lower()
    if key not in SEQUENCE_STYLES:
        raise KeyError(f"Unknown camera style '{style}'. Available: {sorted(SEQUENCE_STYLES)}")

    presets, default_cut = SEQUENCE_STYLES[key]
    cut = cut_frames or default_cut
    rng = random.Random(seed)

    if cut_points:
        boundaries = sorted({int(c) for c in cut_points if 0 <= c <= total_frames})
        if not boundaries or boundaries[0] != 0:
            boundaries.insert(0, 0)
    else:
        boundaries = list(range(0, max(1, total_frames), max(1, cut)))
    if boundaries[-1] < total_frames:
        boundaries.append(total_frames)

    motion = VmdMotion(model_name="カメラ・照明")
    base_x, base_y, base_z = m3.vec3(look_at)

    for i, start in enumerate(boundaries[:-1]):
        end = boundaries[i + 1]
        preset = presets[i % len(presets)]
        height = FRAMING_HEIGHT.get(preset, 11.0)
        shot = make_shot(
            preset, start, end,
            look_at=(base_x, base_y + height, base_z),
        )

        # Slow orbit within the shot keeps a static pose alive.
        if orbit:
            drift = rng.uniform(-14.0, 14.0)
            pitch, yaw, roll = shot.angles
            motion.camera_frames.append(shot.to_camera_frame(start))
            end_shot = Shot(
                start_frame=end, end_frame=end,
                look_at=shot.look_at,
                distance=shot.distance * rng.uniform(0.9, 1.08),
                angles=(pitch, yaw + drift, roll),
                fov=shot.fov,
                easing="ease_in_out",
            )
            motion.camera_frames.append(end_shot.to_camera_frame(max(start + 1, end - 1)))
        else:
            motion.camera_frames.append(shot.to_camera_frame(start))

    motion.camera_frames.sort(key=lambda c: c.frame)
    return motion


def build_tracking_camera(
    subject_positions: dict[int, Vec3],
    *,
    preset: str = "medium",
    smooth_window: int = 3,
    lead_frames: int = 0,
) -> VmdMotion:
    """Follow a moving subject.

    *subject_positions* maps frame -> the tracked bone's world position.
    ``lead_frames`` makes the camera anticipate the movement (a real operator
    leads the action rather than chasing it).
    """
    if not subject_positions:
        return VmdMotion(model_name="カメラ・照明")

    frames = sorted(subject_positions)
    height = FRAMING_HEIGHT.get(preset.lower(), 11.0)
    distance, angles, fov, _ = SHOT_PRESETS.get(
        preset.lower(), SHOT_PRESETS["medium"]
    )

    # Smooth the target path so the camera does not jitter with the subject.
    smoothed: dict[int, Vec3] = {}
    half = max(0, smooth_window // 2)
    for i, frame in enumerate(frames):
        lo, hi = max(0, i - half), min(len(frames), i + half + 1)
        chunk = [subject_positions[frames[j]] for j in range(lo, hi)]
        smoothed[frame] = (
            sum(p[0] for p in chunk) / len(chunk),
            sum(p[1] for p in chunk) / len(chunk),
            sum(p[2] for p in chunk) / len(chunk),
        )

    motion = VmdMotion(model_name="カメラ・照明")
    for i, frame in enumerate(frames):
        source_frame = frames[min(len(frames) - 1, i + lead_frames)] if lead_frames else frame
        x, y, z = smoothed[source_frame]
        shot = Shot(
            start_frame=frame, end_frame=frame,
            look_at=(x, y + height, z),
            distance=distance, angles=angles, fov=fov,
        )
        motion.camera_frames.append(shot.to_camera_frame(frame))

    return motion


def build_dolly(
    start_frame: int,
    end_frame: int,
    *,
    from_preset: str = "wide",
    to_preset: str = "close_up",
    look_at: Vec3 = (0.0, 0.0, 0.0),
    easing: str = "ease_in_out",
    steps: int = 8,
) -> VmdMotion:
    """A smooth push-in / pull-out between two framings."""
    a = make_shot(from_preset, start_frame, end_frame, easing=easing)
    b = make_shot(to_preset, start_frame, end_frame, easing=easing)
    bx, by, bz = m3.vec3(look_at)

    motion = VmdMotion(model_name="カメラ・照明")
    span = max(1, end_frame - start_frame)
    for i in range(steps + 1):
        t_linear = i / steps
        t = m3.apply_easing(easing, t_linear)
        frame = start_frame + int(round(span * t_linear))
        shot = Shot(
            start_frame=frame, end_frame=frame,
            look_at=(
                bx + (a.look_at[0] + (b.look_at[0] - a.look_at[0]) * t),
                by + (a.look_at[1] + (b.look_at[1] - a.look_at[1]) * t),
                bz + (a.look_at[2] + (b.look_at[2] - a.look_at[2]) * t),
            ),
            distance=a.distance + (b.distance - a.distance) * t,
            angles=m3.vec_lerp(a.angles, b.angles, t),
            fov=int(round(a.fov + (b.fov - a.fov) * t)),
            easing=easing,
        )
        motion.camera_frames.append(shot.to_camera_frame(frame))
    return motion


def build_orbit(
    start_frame: int,
    end_frame: int,
    *,
    look_at: Vec3 = (0.0, 11.0, 0.0),
    distance: float = 30.0,
    revolutions: float = 1.0,
    start_yaw: float = 0.0,
    pitch: float = 5.0,
    fov: int = 30,
    steps: int = 24,
) -> VmdMotion:
    """A full or partial circle around the subject."""
    motion = VmdMotion(model_name="カメラ・照明")
    span = max(1, end_frame - start_frame)
    for i in range(steps + 1):
        t = i / steps
        frame = start_frame + int(round(span * t))
        yaw = start_yaw + 360.0 * revolutions * t
        shot = Shot(
            start_frame=frame, end_frame=frame,
            look_at=look_at, distance=distance,
            angles=(pitch, yaw, 0.0), fov=fov, easing="linear",
        )
        motion.camera_frames.append(shot.to_camera_frame(frame))
    return motion


def shots_to_motion(shots: Sequence[Shot]) -> VmdMotion:
    """Turn an explicit shot list into a camera VMD."""
    motion = VmdMotion(model_name="カメラ・照明")
    for shot in shots:
        motion.camera_frames.append(shot.to_camera_frame(shot.start_frame))
        if shot.end_frame > shot.start_frame:
            motion.camera_frames.append(shot.to_camera_frame(shot.end_frame))
    motion.camera_frames.sort(key=lambda c: c.frame)
    return motion


def describe_presets() -> dict:
    """Reference material for the LLM."""
    return {
        "shots": {
            name: {
                "distance": d,
                "angles_deg": list(a),
                "fov": f,
                "description": desc,
            }
            for name, (d, a, f, desc) in SHOT_PRESETS.items()
        },
        "styles": {
            name: {"shots": shots, "default_cut_frames": cut}
            for name, (shots, cut) in SEQUENCE_STYLES.items()
        },
    }
