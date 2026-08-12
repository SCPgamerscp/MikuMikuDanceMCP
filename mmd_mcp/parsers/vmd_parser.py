"""Vocaloid Motion Data (.vmd) reader / writer.

Format reference (little-endian throughout, Shift-JIS strings):

    char[30]  signature  "Vocaloid Motion Data 0002" (or "... file" for v1)
    char[20]  model name (10 bytes in the ancient v1 layout)
    u32       bone frame count
      per frame:
        char[15] bone name
        u32      frame number
        f32[3]   position (x, y, z)
        f32[4]   rotation quaternion (x, y, z, w)
        u8[64]   interpolation matrix (4 bezier control points x 4 channels)
    u32       morph frame count
      per frame: char[15] name, u32 frame, f32 weight
    u32       camera frame count
      per frame: u32 frame, f32 distance, f32[3] pos, f32[3] rot(euler),
                 u8[24] interpolation, u32 fov, u8 perspective
    u32       light frame count   -> u32 frame, f32[3] rgb, f32[3] direction
    u32       self-shadow count   -> u32 frame, u8 mode, f32 distance
    u32       IK/visibility count -> u32 frame, u8 visible, u32 ik_count,
                                     [char[20] name, u8 enabled] * ik_count

Trailing sections are optional -- many tools emit truncated files, so every
count block is guarded and simply yields an empty list at EOF.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .binary_io import BinaryReader, BinaryWriter

VMD_SIGNATURE_V2 = "Vocaloid Motion Data 0002"
VMD_SIGNATURE_V1 = "Vocaloid Motion Data file"
SIGNATURE_SIZE = 30
MODEL_NAME_SIZE_V2 = 20
MODEL_NAME_SIZE_V1 = 10
BONE_NAME_SIZE = 15
MORPH_NAME_SIZE = 15
IK_NAME_SIZE = 20

#: MMD's default "linear" bone interpolation matrix (64 bytes).
DEFAULT_BONE_INTERPOLATION: tuple[int, ...] = (
    20, 20, 0, 0, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 0,
    20, 20, 0, 0, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 0, 0,
    20, 0, 0, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 0, 0, 0,
    0, 0, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 0, 0, 0, 0,
)

#: Default camera interpolation (24 bytes: x, y, z, rot, distance, fov).
DEFAULT_CAMERA_INTERPOLATION: tuple[int, ...] = (
    20, 107, 20, 107, 20, 107, 20, 107, 20, 107, 20, 107,
    20, 107, 20, 107, 20, 107, 20, 107, 20, 107, 20, 107,
)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class BoneFrame:
    """One bone keyframe."""

    name: str
    frame: int
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # xyzw
    interpolation: tuple[int, ...] = DEFAULT_BONE_INTERPOLATION

    def copy(self, **overrides) -> "BoneFrame":
        data = {
            "name": self.name,
            "frame": self.frame,
            "position": self.position,
            "rotation": self.rotation,
            "interpolation": self.interpolation,
        }
        data.update(overrides)
        return BoneFrame(**data)

    # -- bezier accessors ---------------------------------------------------
    def get_bezier(self, channel: int) -> tuple[int, int, int, int]:
        """Return ``(x1, y1, x2, y2)`` for *channel* (0=X 1=Y 2=Z 3=rotation).

        MMD stores the 4x4x4 interpolation matrix column-major and repeats each
        value; the canonical read positions are ``[c]``, ``[c+4]``, ``[c+8]``
        and ``[c+12]``.
        """
        if not 0 <= channel <= 3:
            raise ValueError("channel must be 0..3 (X, Y, Z, rotation)")
        m = self.interpolation
        return (m[channel], m[channel + 4], m[channel + 8], m[channel + 12])

    def set_bezier(self, channel: int, x1: int, y1: int, x2: int, y2: int) -> None:
        """Write ``(x1, y1, x2, y2)`` into every mirrored slot MMD reads."""
        if not 0 <= channel <= 3:
            raise ValueError("channel must be 0..3 (X, Y, Z, rotation)")
        values = [max(0, min(127, int(v))) for v in (x1, y1, x2, y2)]
        m = list(self.interpolation) + [0] * (64 - len(self.interpolation))
        # Row 0 holds x1, row 1 y1, row 2 x2, row 3 y2 - mirrored into the
        # three redundant 16-byte blocks MMD keeps for legacy reasons.
        for block in range(4):
            base = block * 16
            for row, value in enumerate(values):
                index = base + row * 4 + channel - block
                if 0 <= index < 64 and index >= base:
                    m[index] = value
        for row, value in enumerate(values):
            m[row * 4 + channel] = value
        self.interpolation = tuple(m[:64])


@dataclass(slots=True)
class MorphFrame:
    name: str
    frame: int
    weight: float = 0.0


@dataclass(slots=True)
class CameraFrame:
    frame: int
    distance: float = -45.0
    position: tuple[float, float, float] = (0.0, 10.0, 0.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)  # euler radians
    interpolation: tuple[int, ...] = DEFAULT_CAMERA_INTERPOLATION
    fov: int = 30
    perspective: bool = True


@dataclass(slots=True)
class LightFrame:
    frame: int
    color: tuple[float, float, float] = (0.602, 0.602, 0.602)
    direction: tuple[float, float, float] = (-0.5, -1.0, -0.5)


@dataclass(slots=True)
class SelfShadowFrame:
    frame: int
    mode: int = 0
    distance: float = 0.0


@dataclass(slots=True)
class ShowIKFrame:
    frame: int
    visible: bool = True
    ik_states: dict[str, bool] = field(default_factory=dict)


@dataclass(slots=True)
class VmdMotion:
    """An in-memory .vmd file."""

    model_name: str = "カメラ・照明"
    signature: str = VMD_SIGNATURE_V2
    bone_frames: list[BoneFrame] = field(default_factory=list)
    morph_frames: list[MorphFrame] = field(default_factory=list)
    camera_frames: list[CameraFrame] = field(default_factory=list)
    light_frames: list[LightFrame] = field(default_factory=list)
    self_shadow_frames: list[SelfShadowFrame] = field(default_factory=list)
    show_ik_frames: list[ShowIKFrame] = field(default_factory=list)
    source_path: Path | None = None

    # ------------------------------------------------------------ inspection
    @property
    def max_frame(self) -> int:
        frames = [0]
        frames += [f.frame for f in self.bone_frames]
        frames += [f.frame for f in self.morph_frames]
        frames += [f.frame for f in self.camera_frames]
        frames += [f.frame for f in self.light_frames]
        frames += [f.frame for f in self.self_shadow_frames]
        frames += [f.frame for f in self.show_ik_frames]
        return max(frames)

    @property
    def bone_names(self) -> list[str]:
        seen: dict[str, None] = {}
        for f in self.bone_frames:
            seen.setdefault(f.name, None)
        return list(seen)

    @property
    def morph_names(self) -> list[str]:
        seen: dict[str, None] = {}
        for f in self.morph_frames:
            seen.setdefault(f.name, None)
        return list(seen)

    def duration_seconds(self, fps: int = 30) -> float:
        return self.max_frame / float(fps)

    def frames_for_bone(self, name: str) -> list[BoneFrame]:
        return sorted(
            (f for f in self.bone_frames if f.name == name), key=lambda f: f.frame
        )

    def frames_for_morph(self, name: str) -> list[MorphFrame]:
        return sorted(
            (f for f in self.morph_frames if f.name == name), key=lambda f: f.frame
        )

    def summary(self) -> dict:
        return {
            "model_name": self.model_name,
            "max_frame": self.max_frame,
            "duration_sec_30fps": round(self.duration_seconds(30), 3),
            "bone_frame_count": len(self.bone_frames),
            "morph_frame_count": len(self.morph_frames),
            "camera_frame_count": len(self.camera_frames),
            "light_frame_count": len(self.light_frames),
            "self_shadow_frame_count": len(self.self_shadow_frames),
            "show_ik_frame_count": len(self.show_ik_frames),
            "unique_bones": len(self.bone_names),
            "unique_morphs": len(self.morph_names),
            "source_path": str(self.source_path) if self.source_path else None,
        }

    # ------------------------------------------------------------- mutation
    def add_bone_frame(self, frame: BoneFrame, replace: bool = True) -> None:
        if replace:
            self.bone_frames = [
                f for f in self.bone_frames
                if not (f.name == frame.name and f.frame == frame.frame)
            ]
        self.bone_frames.append(frame)

    def add_morph_frame(self, frame: MorphFrame, replace: bool = True) -> None:
        if replace:
            self.morph_frames = [
                f for f in self.morph_frames
                if not (f.name == frame.name and f.frame == frame.frame)
            ]
        self.morph_frames.append(frame)

    def extend(self, frames: Iterable[BoneFrame | MorphFrame | CameraFrame]) -> None:
        for f in frames:
            if isinstance(f, BoneFrame):
                self.add_bone_frame(f)
            elif isinstance(f, MorphFrame):
                self.add_morph_frame(f)
            elif isinstance(f, CameraFrame):
                self.camera_frames.append(f)

    def sort(self) -> "VmdMotion":
        """Order every channel by (name, frame) -- MMD prefers sorted input."""
        self.bone_frames.sort(key=lambda f: (f.name, f.frame))
        self.morph_frames.sort(key=lambda f: (f.name, f.frame))
        self.camera_frames.sort(key=lambda f: f.frame)
        self.light_frames.sort(key=lambda f: f.frame)
        self.self_shadow_frames.sort(key=lambda f: f.frame)
        self.show_ik_frames.sort(key=lambda f: f.frame)
        return self

    def shift(self, delta_frames: int) -> "VmdMotion":
        """Move every key by *delta_frames* (clamped at 0)."""
        def _s(v: int) -> int:
            return max(0, v + delta_frames)

        for f in self.bone_frames:
            f.frame = _s(f.frame)
        for f in self.morph_frames:
            f.frame = _s(f.frame)
        for cf in self.camera_frames:
            cf.frame = _s(cf.frame)
        for lf in self.light_frames:
            lf.frame = _s(lf.frame)
        for sf in self.self_shadow_frames:
            sf.frame = _s(sf.frame)
        for kf in self.show_ik_frames:
            kf.frame = _s(kf.frame)
        return self

    def filter_bones(self, names: Sequence[str], keep: bool = True) -> "VmdMotion":
        """Return a copy containing only (or excluding) *names*."""
        wanted = set(names)
        clone = VmdMotion(
            model_name=self.model_name,
            signature=self.signature,
            bone_frames=[
                f.copy() for f in self.bone_frames if (f.name in wanted) == keep
            ],
            morph_frames=list(self.morph_frames),
            camera_frames=list(self.camera_frames),
            light_frames=list(self.light_frames),
            self_shadow_frames=list(self.self_shadow_frames),
            show_ik_frames=list(self.show_ik_frames),
        )
        return clone


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def _read_count(reader: BinaryReader) -> int:
    """Read a section count, tolerating truncated legacy files."""
    if reader.remaining() < 4:
        return 0
    return reader.read_u32()


def parse_vmd(data: bytes, source: Path | None = None) -> VmdMotion:
    """Parse VMD bytes into a :class:`VmdMotion`."""
    reader = BinaryReader(data)
    signature = reader.read_fixed_str(SIGNATURE_SIZE)
    if "Vocaloid Motion Data" not in signature:
        raise ValueError(
            f"Not a VMD file: signature was {signature!r} "
            f"(expected to contain 'Vocaloid Motion Data')."
        )
    is_v1 = "0002" not in signature
    name_size = MODEL_NAME_SIZE_V1 if is_v1 else MODEL_NAME_SIZE_V2
    model_name = reader.read_fixed_str(name_size)

    motion = VmdMotion(
        model_name=model_name,
        signature=VMD_SIGNATURE_V1 if is_v1 else VMD_SIGNATURE_V2,
        source_path=source,
    )

    # -- bones
    for _ in range(_read_count(reader)):
        name = reader.read_fixed_str(BONE_NAME_SIZE)
        frame = reader.read_u32()
        px, py, pz = reader.read_vec(3)
        rx, ry, rz, rw = reader.read_vec(4)
        interp = tuple(reader.read_bytes(64))
        motion.bone_frames.append(
            BoneFrame(
                name=name,
                frame=frame,
                position=(px, py, pz),
                rotation=(rx, ry, rz, rw),
                interpolation=interp,
            )
        )

    # -- morphs
    for _ in range(_read_count(reader)):
        name = reader.read_fixed_str(MORPH_NAME_SIZE)
        frame = reader.read_u32()
        weight = reader.read_f32()
        motion.morph_frames.append(MorphFrame(name=name, frame=frame, weight=weight))

    # -- camera
    for _ in range(_read_count(reader)):
        frame = reader.read_u32()
        distance = reader.read_f32()
        pos = reader.read_vec(3)
        rot = reader.read_vec(3)
        interp = tuple(reader.read_bytes(24))
        fov = reader.read_u32()
        perspective = reader.read_u8() == 0  # 0 == perspective ON in MMD
        motion.camera_frames.append(
            CameraFrame(
                frame=frame,
                distance=distance,
                position=(pos[0], pos[1], pos[2]),
                rotation=(rot[0], rot[1], rot[2]),
                interpolation=interp,
                fov=fov,
                perspective=perspective,
            )
        )

    # -- light
    for _ in range(_read_count(reader)):
        frame = reader.read_u32()
        color = reader.read_vec(3)
        direction = reader.read_vec(3)
        motion.light_frames.append(
            LightFrame(
                frame=frame,
                color=(color[0], color[1], color[2]),
                direction=(direction[0], direction[1], direction[2]),
            )
        )

    # -- self shadow
    for _ in range(_read_count(reader)):
        frame = reader.read_u32()
        mode = reader.read_u8()
        distance = reader.read_f32()
        motion.self_shadow_frames.append(
            SelfShadowFrame(frame=frame, mode=mode, distance=distance)
        )

    # -- visibility / IK switches
    for _ in range(_read_count(reader)):
        frame = reader.read_u32()
        visible = reader.read_u8() != 0
        ik_count = reader.read_u32()
        states: dict[str, bool] = {}
        for _ in range(ik_count):
            ik_name = reader.read_fixed_str(IK_NAME_SIZE)
            states[ik_name] = reader.read_u8() != 0
        motion.show_ik_frames.append(
            ShowIKFrame(frame=frame, visible=visible, ik_states=states)
        )

    return motion


def read_vmd(path: str | os.PathLike[str]) -> VmdMotion:
    """Read a .vmd file from disk (sandbox check is the caller's job)."""
    p = Path(path)
    return parse_vmd(p.read_bytes(), source=p)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def serialize_vmd(motion: VmdMotion, sort: bool = True) -> bytes:
    """Serialize a :class:`VmdMotion` back to VMD bytes."""
    if sort:
        motion.sort()

    w = BinaryWriter()
    w.fixed_str(VMD_SIGNATURE_V2, SIGNATURE_SIZE)
    w.fixed_str(motion.model_name, MODEL_NAME_SIZE_V2)

    # -- bones
    w.u32(len(motion.bone_frames))
    for f in motion.bone_frames:
        w.fixed_str(f.name, BONE_NAME_SIZE)
        w.u32(f.frame)
        w.vec(f.position)
        w.vec(f.rotation)
        interp = list(f.interpolation)[:64]
        interp += [0] * (64 - len(interp))
        w.raw(bytes(max(0, min(255, int(v))) for v in interp))

    # -- morphs
    w.u32(len(motion.morph_frames))
    for m in motion.morph_frames:
        w.fixed_str(m.name, MORPH_NAME_SIZE)
        w.u32(m.frame)
        w.f32(m.weight)

    # -- camera
    w.u32(len(motion.camera_frames))
    for c in motion.camera_frames:
        w.u32(c.frame)
        w.f32(c.distance)
        w.vec(c.position)
        w.vec(c.rotation)
        interp = list(c.interpolation)[:24]
        interp += [0] * (24 - len(interp))
        w.raw(bytes(max(0, min(255, int(v))) for v in interp))
        w.u32(c.fov)
        w.u8(0 if c.perspective else 1)

    # -- light
    w.u32(len(motion.light_frames))
    for lf in motion.light_frames:
        w.u32(lf.frame)
        w.vec(lf.color)
        w.vec(lf.direction)

    # -- self shadow
    w.u32(len(motion.self_shadow_frames))
    for sf in motion.self_shadow_frames:
        w.u32(sf.frame)
        w.u8(sf.mode)
        w.f32(sf.distance)

    # -- visibility / IK
    w.u32(len(motion.show_ik_frames))
    for kf in motion.show_ik_frames:
        w.u32(kf.frame)
        w.u8(1 if kf.visible else 0)
        w.u32(len(kf.ik_states))
        for ik_name, enabled in kf.ik_states.items():
            w.fixed_str(ik_name, IK_NAME_SIZE)
            w.u8(1 if enabled else 0)

    return w.getvalue()


def write_vmd(
    motion: VmdMotion,
    path: str | os.PathLike[str],
    *,
    sort: bool = True,
    use_sandbox: bool = True,
) -> Path:
    """Write *motion* to *path*.

    ``use_sandbox=True`` (the default) routes the write through
    :func:`mmd_mcp.security.safe_write_bytes` so it cannot escape the
    workspace. Tests and library users can opt out.
    """
    data = serialize_vmd(motion, sort=sort)
    if use_sandbox:
        from ..security import safe_write_bytes

        return safe_write_bytes(path, data)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target
