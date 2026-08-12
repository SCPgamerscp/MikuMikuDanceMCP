"""Lighting, environment and MME effect direction.

Spec 4.4.  Three related but distinct concerns live here:

1. **MMD's built-in light** -- a single directional light with an RGB colour and
   a direction vector, keyed on the camera/light VMD track.  That is genuinely
   all MMD gives you natively, which is why ``build_light_gradient`` matters:
   a sunset is not one key, it is a *ramp* of keys, and hand-authoring that in
   the MMD UI is miserable.
2. **MME (MikuMikuEffect) parameters** -- AutoLuminous, RayMMD, diffusion and
   friends.  MME state is not stored in the VMD at all; it lives in the .emm
   sidecar and in the effect's own .fx constants.  We therefore emit an
   *effect plan*: a declarative description that the GUI-automation layer
   (``win32_gui``) replays into MMD, or that a human can apply by hand.
3. **Environment physics** -- wind and gravity.  MMD has no native wind, so
   wind is expressed as a plan against the physics panel / an accessory-driven
   controller.  Gravity *is* native (加速度 / 方向) and can be scripted.

Nothing in this module talks to Windows.  It produces data; the GUI layer
performs.  That split is what lets the whole thing be unit-tested on Linux.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from ..parsers.vmd_parser import LightFrame, SelfShadowFrame, VmdMotion
from .math_3d import EASING_PRESETS, Vec3, apply_easing, clamp, vec_normalize

__all__ = [
    "LIGHT_PRESETS",
    "LightKey",
    "GRADIENT_PRESETS",
    "MME_PRESETS",
    "EffectSetting",
    "EffectPlan",
    "WindKey",
    "GravityKey",
    "EnvironmentPlan",
    "make_light_frame",
    "light_preset",
    "build_light_gradient",
    "build_light_flicker",
    "build_live_lighting",
    "build_self_shadow_track",
    "lighting_to_motion",
    "merge_lighting_into",
    "build_effect_plan",
    "build_wind_track",
    "build_gravity_track",
    "build_environment_plan",
    "describe_lighting",
]


# ---------------------------------------------------------------------------
# Light colour / direction presets
# ---------------------------------------------------------------------------
#
# Colour is 0..1 RGB.  MMD's default is a flat 154/255 grey (0.602).
# Direction is the vector the light *travels along*, so -Y means "from above".

LIGHT_PRESETS: dict[str, tuple[Vec3, Vec3]] = {
    "default": ((0.602, 0.602, 0.602), (-0.5, -1.0, -0.5)),
    "bright": ((0.850, 0.850, 0.850), (-0.5, -1.0, -0.5)),
    "soft": ((0.560, 0.560, 0.600), (-0.4, -1.0, -0.6)),
    "noon": ((0.900, 0.890, 0.860), (-0.15, -1.0, -0.20)),
    "morning": ((0.780, 0.750, 0.680), (-0.80, -0.55, -0.35)),
    "golden_hour": ((0.860, 0.640, 0.420), (-0.90, -0.38, -0.20)),
    "sunset": ((0.780, 0.430, 0.300), (-0.95, -0.28, -0.10)),
    "dusk": ((0.420, 0.360, 0.520), (-0.70, -0.45, -0.30)),
    "night": ((0.230, 0.260, 0.420), (-0.30, -0.85, -0.40)),
    "moonlight": ((0.330, 0.380, 0.560), (-0.35, -0.80, -0.45)),
    "indoor_warm": ((0.700, 0.620, 0.520), (-0.30, -0.95, -0.30)),
    "indoor_cool": ((0.620, 0.660, 0.720), (-0.30, -0.95, -0.30)),
    "stage_white": ((0.950, 0.950, 0.950), (-0.20, -0.95, -0.35)),
    "stage_warm": ((0.900, 0.700, 0.500), (-0.35, -0.90, -0.40)),
    "stage_cool": ((0.500, 0.700, 0.950), (-0.35, -0.90, -0.40)),
    "stage_pink": ((0.950, 0.520, 0.760), (-0.35, -0.90, -0.40)),
    "stage_green": ((0.480, 0.920, 0.560), (-0.35, -0.90, -0.40)),
    "stage_purple": ((0.680, 0.480, 0.960), (-0.35, -0.90, -0.40)),
    "backlight": ((0.820, 0.820, 0.880), (0.10, -0.45, 0.95)),
    "rim": ((0.900, 0.880, 0.950), (0.85, -0.30, 0.45)),
    "horror": ((0.300, 0.330, 0.330), (0.05, 0.95, 0.25)),
    "underwater": ((0.360, 0.640, 0.700), (-0.25, -0.90, -0.30)),
    "dark": ((0.180, 0.180, 0.220), (-0.50, -1.0, -0.50)),
    "blackout": ((0.020, 0.020, 0.030), (-0.50, -1.0, -0.50)),
}


@dataclass(slots=True)
class LightKey:
    """A single lighting state at a frame, expressed in friendly units."""

    frame: int
    color: Vec3 = (0.602, 0.602, 0.602)
    direction: Vec3 = (-0.5, -1.0, -0.5)
    easing: str = "ease_in_out"
    label: str = ""

    def to_light_frame(self) -> LightFrame:
        r, g, b = (clamp(float(c), 0.0, 1.0) for c in self.color)
        return LightFrame(
            frame=int(self.frame),
            color=(r, g, b),
            direction=tuple(float(v) for v in self.direction),  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict:
        return {
            "frame": self.frame,
            "color": list(self.color),
            "direction": list(self.direction),
            "easing": self.easing,
            "label": self.label,
        }


def light_preset(name: str) -> tuple[Vec3, Vec3]:
    """Look up a preset, raising a helpful error listing the alternatives."""

    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in LIGHT_PRESETS:
        raise KeyError(
            f"unknown light preset {name!r}; available: {', '.join(sorted(LIGHT_PRESETS))}"
        )
    return LIGHT_PRESETS[key]


def make_light_frame(
    frame: int,
    preset: str | None = None,
    *,
    color: Vec3 | None = None,
    direction: Vec3 | None = None,
    intensity: float = 1.0,
) -> LightFrame:
    """Build one :class:`LightFrame`.

    ``intensity`` scales the preset colour, which is how MMD users actually
    think about "make it dimmer" -- they do not want a different hue.
    """

    base_color, base_dir = light_preset(preset) if preset else LIGHT_PRESETS["default"]
    col = tuple(color) if color is not None else base_color
    dirv = tuple(direction) if direction is not None else base_dir
    col = tuple(clamp(float(c) * float(intensity), 0.0, 1.0) for c in col)
    return LightFrame(frame=int(frame), color=col, direction=tuple(float(v) for v in dirv))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------
#
# A gradient preset is an ordered list of (position 0..1, light preset name).
# ``build_light_gradient`` samples between them so a 30-second sunset is one
# call rather than forty hand-placed keys.

GRADIENT_PRESETS: dict[str, list[tuple[float, str]]] = {
    "sunset": [
        (0.00, "noon"),
        (0.35, "golden_hour"),
        (0.70, "sunset"),
        (0.88, "dusk"),
        (1.00, "night"),
    ],
    "sunrise": [
        (0.00, "night"),
        (0.20, "dusk"),
        (0.45, "golden_hour"),
        (0.75, "morning"),
        (1.00, "noon"),
    ],
    "day_to_night": [
        (0.00, "bright"),
        (0.50, "sunset"),
        (1.00, "moonlight"),
    ],
    "fade_in": [(0.00, "blackout"), (1.00, "default")],
    "fade_out": [(0.00, "default"), (1.00, "blackout")],
    "live_warm_cool": [
        (0.00, "stage_warm"),
        (0.50, "stage_cool"),
        (1.00, "stage_warm"),
    ],
    "live_rainbow": [
        (0.00, "stage_pink"),
        (0.25, "stage_purple"),
        (0.50, "stage_cool"),
        (0.75, "stage_green"),
        (1.00, "stage_pink"),
    ],
    "ballad": [
        (0.00, "moonlight"),
        (0.50, "indoor_cool"),
        (1.00, "moonlight"),
    ],
    "dive": [
        (0.00, "noon"),
        (0.40, "indoor_cool"),
        (1.00, "underwater"),
    ],
    "dread": [
        (0.00, "indoor_cool"),
        (0.60, "dark"),
        (1.00, "horror"),
    ],
}


def _lerp_vec(a: Sequence[float], b: Sequence[float], t: float) -> Vec3:
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def build_light_gradient(
    start_frame: int,
    end_frame: int,
    *,
    preset: str | None = "sunset",
    stops: Sequence[tuple[float, str]] | None = None,
    steps: int = 12,
    easing: str = "ease_in_out",
    intensity: float = 1.0,
) -> list[LightFrame]:
    """Sample a colour/direction ramp into discrete MMD light keys.

    MMD interpolates light keys linearly with no Bezier handles, so easing has
    to be baked into the *sample spacing*.  That is exactly what ``apply_easing``
    does here: we walk uniform time but sample the gradient at eased positions.
    """

    if end_frame <= start_frame:
        raise ValueError("end_frame must be greater than start_frame")
    steps = max(2, int(steps))

    table = list(stops) if stops else GRADIENT_PRESETS.get(str(preset).lower(), [])
    if not table:
        raise KeyError(
            f"unknown gradient {preset!r}; available: {', '.join(sorted(GRADIENT_PRESETS))}"
        )
    table = sorted(((float(p), n) for p, n in table), key=lambda item: item[0])

    resolved = [(pos, light_preset(name)) for pos, name in table]

    frames: list[LightFrame] = []
    span = end_frame - start_frame
    for i in range(steps):
        raw_t = i / (steps - 1)
        t = apply_easing(easing, raw_t) if easing in EASING_PRESETS else raw_t
        color, direction = _sample_gradient(resolved, t)
        frame = start_frame + int(round(raw_t * span))
        frames.append(
            LightFrame(
                frame=frame,
                color=tuple(clamp(c * intensity, 0.0, 1.0) for c in color),  # type: ignore[arg-type]
                direction=vec_normalize(direction) if any(direction) else direction,
            )
        )
    return _dedupe_light_frames(frames)


def _sample_gradient(
    resolved: Sequence[tuple[float, tuple[Vec3, Vec3]]], t: float
) -> tuple[Vec3, Vec3]:
    t = clamp(t, 0.0, 1.0)
    if t <= resolved[0][0]:
        return resolved[0][1]
    if t >= resolved[-1][0]:
        return resolved[-1][1]
    for i in range(len(resolved) - 1):
        p0, (c0, d0) = resolved[i]
        p1, (c1, d1) = resolved[i + 1]
        if p0 <= t <= p1:
            local = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
            return _lerp_vec(c0, c1, local), _lerp_vec(d0, d1, local)
    return resolved[-1][1]


def _dedupe_light_frames(frames: Iterable[LightFrame]) -> list[LightFrame]:
    seen: dict[int, LightFrame] = {}
    for f in frames:
        seen[f.frame] = f
    return [seen[k] for k in sorted(seen)]


def build_light_flicker(
    start_frame: int,
    end_frame: int,
    *,
    preset: str = "indoor_warm",
    amplitude: float = 0.18,
    period_frames: int = 7,
    seed: int | None = None,
) -> list[LightFrame]:
    """Candle / broken-fluorescent flicker.

    Deterministic when ``seed`` is given so a re-render matches the previous
    take -- important, because re-rendering half a shot with different flicker
    is instantly visible in a cut.
    """

    import random

    rng = random.Random(seed)
    color, direction = light_preset(preset)
    frames: list[LightFrame] = []
    period = max(1, int(period_frames))
    for frame in range(int(start_frame), int(end_frame) + 1, period):
        jitter = 1.0 + rng.uniform(-amplitude, amplitude)
        frames.append(
            LightFrame(
                frame=frame,
                color=tuple(clamp(c * jitter, 0.0, 1.0) for c in color),  # type: ignore[arg-type]
                direction=direction,
            )
        )
    return frames


def build_live_lighting(
    total_frames: int,
    *,
    beat_frames: Sequence[int] | None = None,
    palette: Sequence[str] = ("stage_pink", "stage_cool", "stage_purple", "stage_green"),
    start_frame: int = 0,
    change_every: int = 4,
    punch: float = 1.25,
    punch_frames: int = 2,
) -> list[LightFrame]:
    """Concert lighting that changes colour on the beat.

    Feed ``beat_frames`` from :mod:`mmd_mcp.audio_sync.bpm_analyzer` and the
    colours land on the music instead of on an arbitrary metronome.  Each change
    gets a short over-bright "punch" key, which is what reads as a stage strobe.
    """

    if not palette:
        raise ValueError("palette must not be empty")

    if beat_frames:
        change_points = [
            int(f) for i, f in enumerate(sorted(beat_frames)) if i % max(1, change_every) == 0
        ]
    else:
        step = max(4, int(total_frames / max(1, len(palette) * 2)))
        change_points = list(range(int(start_frame), int(start_frame + total_frames), step))

    frames: list[LightFrame] = []
    for i, frame in enumerate(change_points):
        name = palette[i % len(palette)]
        color, direction = light_preset(name)
        frames.append(
            LightFrame(
                frame=frame,
                color=tuple(clamp(c * punch, 0.0, 1.0) for c in color),  # type: ignore[arg-type]
                direction=direction,
            )
        )
        frames.append(
            LightFrame(
                frame=frame + max(1, int(punch_frames)),
                color=color,
                direction=direction,
            )
        )
    return _dedupe_light_frames(frames)


def build_self_shadow_track(
    start_frame: int,
    end_frame: int,
    *,
    mode: int = 1,
    distance: float = 0.0089,
) -> list[SelfShadowFrame]:
    """Self-shadow keys.  mode 0=off, 1=mode1 (near), 2=mode2 (far)."""

    return [
        SelfShadowFrame(frame=int(start_frame), mode=int(mode), distance=float(distance)),
        SelfShadowFrame(frame=int(end_frame), mode=int(mode), distance=float(distance)),
    ]


def lighting_to_motion(
    light_frames: Sequence[LightFrame],
    *,
    self_shadow_frames: Sequence[SelfShadowFrame] | None = None,
    model_name: str = "カメラ・照明",
) -> VmdMotion:
    """Wrap light keys into a camera/light VMD ready to be written to disk."""

    motion = VmdMotion(model_name=model_name)
    motion.light_frames.extend(_dedupe_light_frames(light_frames))
    if self_shadow_frames:
        motion.self_shadow_frames.extend(self_shadow_frames)
    motion.sort()
    return motion


def merge_lighting_into(motion: VmdMotion, light_frames: Sequence[LightFrame]) -> VmdMotion:
    """Add light keys to an existing camera VMD, replacing same-frame keys."""

    existing = {f.frame: f for f in motion.light_frames}
    for f in light_frames:
        existing[f.frame] = f
    motion.light_frames = [existing[k] for k in sorted(existing)]
    return motion


# ---------------------------------------------------------------------------
# MME effect plans
# ---------------------------------------------------------------------------
#
# We cannot write .emm safely (same reasoning as .pmm), and effect constants
# live inside .fx files that belong to the effect author.  So the honest
# deliverable is a plan the GUI layer applies and the user can audit.

MME_PRESETS: dict[str, dict] = {
    "autoluminous": {
        "effect": "AutoLuminous",
        "purpose": "self-illuminating materials bloom (eyes, emitters, neon)",
        "files": ["AutoLuminous4/AutoLuminous.x"],
        "tab": "AutoLuminous",
        "parameters": {
            "LightPower": 1.0,
            "LightSizeScale": 1.0,
            "BlinkSpeed": 0.0,
        },
        "notes": "Load as an accessory. Materials need an emissive-tagged texture to glow.",
    },
    "raymmd": {
        "effect": "Ray-MMD",
        "purpose": "physically based rendering, IBL, HDR skybox",
        "files": ["ray.x", "Skybox/*/Skybox.pmx"],
        "tab": "Main",
        "parameters": {
            "mEnvLightPower": 1.0,
            "mSunLightPower": 1.0,
            "mExposure": 1.0,
        },
        "notes": (
            "Ray-MMD replaces MMD's lighting model. Do not also apply diffusion or "
            "AutoLuminous unless you know the interaction -- double bloom looks washed out."
        ),
    },
    "diffusion": {
        "effect": "Diffusion7",
        "purpose": "soft glow / dreamy bloom",
        "files": ["Diffusion7/Diffusion7.x"],
        "tab": "Diffusion",
        "parameters": {"DiffusionPower": 0.35, "DiffusionRadius": 1.0},
        "notes": "Cheap and reliable; the default look for ballad PVs.",
    },
    "o_toon": {
        "effect": "o_Toon",
        "purpose": "anime-style toon shading with controllable rim",
        "files": ["o_Toon/o_Toon.x"],
        "tab": "o_Toon",
        "parameters": {"ToonStrength": 1.0, "RimPower": 0.5},
        "notes": "Assign per-model in the MME effect mapping panel.",
    },
    "ikbokeh": {
        "effect": "ikBokeh",
        "purpose": "depth of field",
        "files": ["ikBokeh/ikBokeh.x"],
        "tab": "ikBokeh",
        "parameters": {"FocusDistance": 25.0, "Aperture": 0.6},
        "notes": "Focus distance should follow the camera preset's distance.",
    },
    "shadow_works": {
        "effect": "ShadowWorks",
        "purpose": "higher-quality contact shadows than MMD self-shadow",
        "files": ["ShadowWorks/ShadowWorks.x"],
        "tab": "ShadowWorks",
        "parameters": {"ShadowDensity": 0.7},
        "notes": "Turn MMD self-shadow to mode 2 or off to avoid doubling.",
    },
    "greenerscreen": {
        "effect": "GreenerScreen",
        "purpose": "chroma-key background for compositing",
        "files": ["GreenerScreen/GreenerScreen.x"],
        "tab": "Main",
        "parameters": {},
        "notes": "Render to AVI, key out in the NLE, then composite.",
    },
}


@dataclass(slots=True)
class EffectSetting:
    """One parameter change inside one MME effect, optionally at a frame."""

    effect: str
    parameter: str
    value: float | str
    frame: int | None = None
    target: str = "scene"  # scene | model:<name> | accessory:<name>

    def to_dict(self) -> dict:
        return {
            "effect": self.effect,
            "parameter": self.parameter,
            "value": self.value,
            "frame": self.frame,
            "target": self.target,
        }


@dataclass(slots=True)
class EffectPlan:
    """A declarative MME setup the GUI layer (or a human) can apply."""

    effects: list[str] = field(default_factory=list)
    load_files: list[str] = field(default_factory=list)
    settings: list[EffectSetting] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.effects and not self.settings

    def human_summary(self) -> str:
        lines = [f"MME plan: {len(self.effects)} effect(s)"]
        for name in self.effects:
            lines.append(f"  - load {name}")
        for s in self.settings:
            at = "" if s.frame is None else f" @frame {s.frame}"
            lines.append(f"  - {s.effect}.{s.parameter} = {s.value}{at} [{s.target}]")
        for w in self.warnings:
            lines.append(f"  ! {w}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "effects": list(self.effects),
            "load_files": list(self.load_files),
            "settings": [s.to_dict() for s in self.settings],
            "warnings": list(self.warnings),
            "notes": list(self.notes),
            "applied": False,
            "requires_user_approval": True,
        }


def build_effect_plan(
    presets: Sequence[str],
    *,
    overrides: dict[str, dict[str, float]] | None = None,
    target: str = "scene",
) -> EffectPlan:
    """Compose an :class:`EffectPlan` from named MME presets.

    Also emits the conflict warnings that eat hours of a beginner's time:
    Ray-MMD plus a second bloom effect, or ShadowWorks plus MMD self-shadow.
    """

    plan = EffectPlan()
    overrides = overrides or {}
    chosen: list[str] = []

    for raw in presets:
        key = raw.strip().lower().replace(" ", "_").replace("-", "_")
        spec = MME_PRESETS.get(key)
        if spec is None:
            plan.warnings.append(
                f"unknown MME preset {raw!r}; known: {', '.join(sorted(MME_PRESETS))}"
            )
            continue
        chosen.append(key)
        plan.effects.append(spec["effect"])
        plan.load_files.extend(spec.get("files", []))
        plan.notes.append(f"{spec['effect']}: {spec['purpose']}. {spec.get('notes', '')}".strip())

        params = dict(spec.get("parameters", {}))
        params.update(overrides.get(key, {}))
        for pname, pvalue in params.items():
            plan.settings.append(
                EffectSetting(effect=spec["effect"], parameter=pname, value=pvalue, target=target)
            )

    if "raymmd" in chosen and ("diffusion" in chosen or "autoluminous" in chosen):
        plan.warnings.append(
            "Ray-MMD already provides bloom/emissive handling; stacking Diffusion or "
            "AutoLuminous on top usually blows out highlights."
        )
    if "shadow_works" in chosen:
        plan.warnings.append(
            "ShadowWorks is in use -- set MMD self-shadow to mode 2 or off to avoid doubled shadows."
        )
    return plan


# ---------------------------------------------------------------------------
# Environment: wind and gravity
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class WindKey:
    """Wind at a frame.  Direction is normalised; speed is in MMD units/sec."""

    frame: int
    direction: Vec3 = (1.0, 0.0, 0.0)
    speed: float = 0.0
    turbulence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "frame": self.frame,
            "direction": list(self.direction),
            "speed": round(self.speed, 4),
            "turbulence": round(self.turbulence, 4),
        }


@dataclass(slots=True)
class GravityKey:
    """MMD's native physics gravity: acceleration magnitude plus a direction."""

    frame: int
    acceleration: float = 9.8
    direction: Vec3 = (0.0, -1.0, 0.0)
    noise: int = 0

    def to_dict(self) -> dict:
        return {
            "frame": self.frame,
            "acceleration": round(self.acceleration, 4),
            "direction": list(self.direction),
            "noise": int(self.noise),
        }


GRAVITY_PRESETS: dict[str, tuple[float, Vec3, int]] = {
    "earth": (9.8, (0.0, -1.0, 0.0), 0),
    "moon": (1.62, (0.0, -1.0, 0.0), 0),
    "zero_g": (0.0, (0.0, -1.0, 0.0), 0),
    "underwater": (2.4, (0.0, -1.0, 0.0), 12),
    "heavy": (24.0, (0.0, -1.0, 0.0), 0),
    "sideways": (9.8, (1.0, -0.2, 0.0), 0),
    "updraft": (4.0, (0.0, 1.0, 0.0), 6),
}


@dataclass(slots=True)
class EnvironmentPlan:
    """Wind + gravity timeline.  Gravity is native; wind is advisory."""

    wind: list[WindKey] = field(default_factory=list)
    gravity: list[GravityKey] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "wind": [w.to_dict() for w in self.wind],
            "gravity": [g.to_dict() for g in self.gravity],
            "notes": list(self.notes),
            "applied": False,
            "requires_user_approval": True,
        }


def build_wind_track(
    start_frame: int,
    end_frame: int,
    *,
    direction: Vec3 = (1.0, 0.0, 0.2),
    base_speed: float = 1.0,
    gust_speed: float = 2.4,
    gust_period_frames: int = 60,
    turbulence: float = 0.25,
    steps: int = 16,
) -> list[WindKey]:
    """A breathing wind curve: base speed with a sinusoidal gust on top.

    Constant wind looks dead.  The gust cycle is what sells hair and skirt
    physics as "outdoors" rather than "a fan someone left on".
    """

    if end_frame <= start_frame:
        raise ValueError("end_frame must be greater than start_frame")
    steps = max(2, int(steps))
    dirv = vec_normalize(direction)
    span = end_frame - start_frame
    keys: list[WindKey] = []
    for i in range(steps):
        t = i / (steps - 1)
        frame = start_frame + int(round(t * span))
        phase = 2.0 * math.pi * (frame - start_frame) / max(1.0, float(gust_period_frames))
        gust = 0.5 * (1.0 - math.cos(phase))
        speed = base_speed + (gust_speed - base_speed) * gust
        keys.append(
            WindKey(frame=frame, direction=dirv, speed=speed, turbulence=turbulence * gust)
        )
    return keys


def build_gravity_track(
    keyframes: Sequence[tuple[int, str]] | None = None,
    *,
    start_frame: int = 0,
    preset: str = "earth",
    end_frame: int | None = None,
) -> list[GravityKey]:
    """Gravity keys from ``(frame, preset_name)`` pairs, or one constant preset."""

    def _resolve(name: str) -> tuple[float, Vec3, int]:
        key = name.strip().lower().replace(" ", "_").replace("-", "_")
        if key not in GRAVITY_PRESETS:
            raise KeyError(
                f"unknown gravity preset {name!r}; available: {', '.join(sorted(GRAVITY_PRESETS))}"
            )
        return GRAVITY_PRESETS[key]

    if keyframes:
        out = []
        for frame, name in sorted(keyframes, key=lambda kv: kv[0]):
            accel, direction, noise = _resolve(name)
            out.append(
                GravityKey(
                    frame=int(frame), acceleration=accel, direction=direction, noise=noise
                )
            )
        return out

    accel, direction, noise = _resolve(preset)
    keys = [
        GravityKey(
            frame=int(start_frame), acceleration=accel, direction=direction, noise=noise
        )
    ]
    if end_frame is not None and end_frame > start_frame:
        keys.append(
            GravityKey(
                frame=int(end_frame), acceleration=accel, direction=direction, noise=noise
            )
        )
    return keys


def build_environment_plan(
    start_frame: int,
    end_frame: int,
    *,
    scenario: str = "outdoor_breeze",
) -> EnvironmentPlan:
    """Preset combinations of wind + gravity for common shooting situations."""

    scenario = scenario.strip().lower().replace(" ", "_").replace("-", "_")
    plan = EnvironmentPlan()

    if scenario in {"indoor", "still"}:
        plan.gravity = build_gravity_track(start_frame=start_frame, preset="earth", end_frame=end_frame)
        plan.notes.append("No wind. Physics left at MMD defaults.")
    elif scenario == "outdoor_breeze":
        plan.wind = build_wind_track(start_frame, end_frame, base_speed=0.8, gust_speed=2.0)
        plan.gravity = build_gravity_track(start_frame=start_frame, preset="earth", end_frame=end_frame)
        plan.notes.append("Gentle gusting breeze; good for outdoor dialogue and idle shots.")
    elif scenario == "storm":
        plan.wind = build_wind_track(
            start_frame, end_frame, base_speed=3.0, gust_speed=7.5,
            gust_period_frames=28, turbulence=0.8, steps=28,
        )
        plan.gravity = build_gravity_track(start_frame=start_frame, preset="earth", end_frame=end_frame)
        plan.notes.append("Strong turbulent wind. Verify hair/skirt rigid bodies do not clip.")
    elif scenario == "underwater":
        plan.wind = build_wind_track(
            start_frame, end_frame, direction=(0.2, 0.6, 0.1),
            base_speed=0.3, gust_speed=0.9, gust_period_frames=150, turbulence=0.5,
        )
        plan.gravity = build_gravity_track(start_frame=start_frame, preset="underwater", end_frame=end_frame)
        plan.notes.append("Reduced gravity plus slow drift. Pair with the 'dive' light gradient.")
    elif scenario in {"space", "zero_g"}:
        plan.gravity = build_gravity_track(start_frame=start_frame, preset="zero_g", end_frame=end_frame)
        plan.notes.append("Zero gravity: hair and cloth will float and never settle.")
    else:
        raise KeyError(
            "unknown scenario; available: indoor, still, outdoor_breeze, storm, underwater, space"
        )
    return plan


def describe_lighting() -> dict:
    """Reference material the LLM can read instead of guessing preset names."""

    return {
        "light_presets": sorted(LIGHT_PRESETS),
        "gradient_presets": sorted(GRADIENT_PRESETS),
        "mme_presets": {
            name: {"effect": spec["effect"], "purpose": spec["purpose"]}
            for name, spec in sorted(MME_PRESETS.items())
        },
        "gravity_presets": sorted(GRAVITY_PRESETS),
        "environment_scenarios": [
            "indoor", "still", "outdoor_breeze", "storm", "underwater", "space",
        ],
        "notes": [
            "MMD's native light is a single directional light: RGB colour + direction vector.",
            "Light keys interpolate linearly, so gradients need multiple sampled keys.",
            "MME state is not stored in VMD; effect plans are applied through the MMD GUI.",
        ],
    }
