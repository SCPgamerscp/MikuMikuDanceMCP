"""Synthetic MMD assets.

Real .pmx / .pmm files cannot be committed (they are third-party redistributable
models), so the suite builds byte-exact minimal ones instead.  That is the
stronger test anyway: these writers encode the format spec independently of the
parsers, so a stride mistake in either one shows up as a failure.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest

from mmd_mcp.parsers.binary_io import encode_fixed
from mmd_mcp.parsers.vmd_parser import BoneFrame, MorphFrame, VmdMotion

# ---------------------------------------------------------------------------
# PMX writer
# ---------------------------------------------------------------------------

#: A believable humanoid skeleton: (name, parent index, position).
STANDARD_SKELETON: list[tuple[str, int, tuple[float, float, float]]] = [
    ("全ての親", -1, (0.0, 0.0, 0.0)),
    ("センター", 0, (0.0, 8.0, 0.0)),
    ("上半身", 1, (0.0, 12.0, 0.0)),
    ("首", 2, (0.0, 16.0, 0.0)),
    ("頭", 3, (0.0, 17.0, 0.0)),
    ("左肩", 2, (0.6, 15.4, 0.0)),
    ("左腕", 5, (1.6, 15.2, 0.0)),
    ("左ひじ", 6, (3.3, 13.0, 0.0)),
    ("左手首", 7, (5.0, 11.0, 0.0)),
    ("右肩", 2, (-0.6, 15.4, 0.0)),
    ("右腕", 9, (-1.6, 15.2, 0.0)),
    ("右ひじ", 10, (-3.3, 13.0, 0.0)),
    ("右手首", 11, (-5.0, 11.0, 0.0)),
    ("下半身", 1, (0.0, 8.0, 0.0)),
    ("左足", 13, (0.9, 8.0, 0.0)),
    ("左ひざ", 14, (0.9, 4.2, 0.0)),
    ("左足首", 15, (0.9, 1.2, 0.0)),
    ("左つま先", 16, (0.9, 0.0, -1.2)),
    ("右足", 13, (-0.9, 8.0, 0.0)),
    ("右ひざ", 18, (-0.9, 4.2, 0.0)),
    ("右足首", 19, (-0.9, 1.2, 0.0)),
    ("右つま先", 20, (-0.9, 0.0, -1.2)),
    ("左足ＩＫ", 0, (0.9, 1.2, 0.0)),
    ("右足ＩＫ", 0, (-0.9, 1.2, 0.0)),
    ("両目", 4, (0.0, 17.6, 0.0)),
]

STANDARD_MORPHS: list[tuple[str, int]] = [
    ("あ", 3), ("い", 3), ("う", 3), ("え", 3), ("お", 3),
    ("まばたき", 2), ("笑い", 2), ("困る", 1), ("怒り", 1),
]


def _text(value: str, encoding: str = "utf-16-le") -> bytes:
    raw = (value or "").encode(encoding)
    return struct.pack("<i", len(raw)) + raw


def build_pmx(
    name: str = "テストモデル",
    *,
    skeleton: list[tuple[str, int, tuple[float, float, float]]] | None = None,
    morphs: list[tuple[str, int]] | None = None,
    scale: float = 1.0,
    bone_name_map: dict[str, str] | None = None,
    encoding: str = "utf-16-le",
) -> bytes:
    """Serialize a minimal but structurally valid PMX 2.0 model.

    ``scale`` stretches every bone position (used to exercise retarget scaling);
    ``bone_name_map`` renames bones (used to exercise non-standard rigs).
    """

    bones = skeleton if skeleton is not None else STANDARD_SKELETON
    morph_list = morphs if morphs is not None else STANDARD_MORPHS
    rename = bone_name_map or {}

    enc_flag = 0 if encoding == "utf-16-le" else 1

    def text(value: str) -> bytes:
        return _text(value, encoding)

    out = bytearray()
    out += b"PMX "
    out += struct.pack("<f", 2.0)
    out += bytes([8])
    #        enc       addUV  vert tex mat bone morph rb
    out += bytes([enc_flag, 0, 4, 1, 1, 2, 1, 2])
    out += text(name)
    out += text("test model")
    out += text("")
    out += text("")

    out += struct.pack("<i", 0)          # vertex count
    out += struct.pack("<i", 0)          # face index count
    out += struct.pack("<i", 0)          # texture count
    out += struct.pack("<i", 0)          # material count

    out += struct.pack("<i", len(bones))
    for bone_name, parent, pos in bones:
        out += text(rename.get(bone_name, bone_name))
        out += text("")
        out += struct.pack("<3f", pos[0] * scale, pos[1] * scale, pos[2] * scale)
        out += struct.pack("<h", parent)
        out += struct.pack("<i", 0)       # layer
        out += struct.pack("<H", 0x001A)  # rotatable | visible | operable
        out += struct.pack("<3f", 0.0, 1.0, 0.0)   # tail offset (not a bone index)

    out += struct.pack("<i", len(morph_list))
    for morph_name, panel in morph_list:
        out += text(morph_name)
        out += text("")
        out += bytes([panel])
        out += bytes([1])                # vertex morph
        out += struct.pack("<i", 0)      # zero offsets

    out += struct.pack("<i", 0)          # display frames
    out += struct.pack("<i", 0)          # rigid bodies
    out += struct.pack("<i", 0)          # joints
    return bytes(out)


# ---------------------------------------------------------------------------
# PMM writer
# ---------------------------------------------------------------------------


def build_pmm(model_paths: list[str], *, width: int = 1920, height: int = 1080) -> bytes:
    """Serialize a .pmm prologue the conservative parser can read."""

    out = bytearray()
    out += encode_fixed("Polygon Movie maker 0002", 30)
    out += struct.pack("<i", width)
    out += struct.pack("<i", height)
    out += struct.pack("<i", 270)        # keyframe editor width
    out += struct.pack("<f", 30.0)       # view angle
    out += bytes([0, 0])                 # edit-camera / camera-mode flags
    out += bytes([1, 1, 1, 1, 0, 0])     # panel-open booleans (build dependent)
    out += struct.pack("<i", len(model_paths))
    for path in model_paths:
        stem = Path(path.replace("\\", "/")).stem
        out += bytes([0])                # per-model index
        name = stem.encode("shift_jis", errors="replace")
        out += bytes([len(name)]) + name
        name_en = b"model"
        out += bytes([len(name_en)]) + name_en
        out += encode_fixed(path, 256)
        out += b"\x00" * 64              # opaque per-model tail
    out += b"\x00" * 128                 # opaque remainder
    return bytes(out)


# ---------------------------------------------------------------------------
# Motion + audio builders
# ---------------------------------------------------------------------------


def build_motion(model_name: str = "テストモデル") -> VmdMotion:
    """A small motion with position, rotation, morphs and non-default easing."""
    motion = VmdMotion(model_name=model_name)
    motion.bone_frames = [
        BoneFrame(name="センター", frame=0, position=(0.0, 0.0, 0.0)),
        BoneFrame(name="センター", frame=30, position=(1.5, 2.0, -3.25)),
        BoneFrame(name="頭", frame=0, rotation=(0.0, 0.0, 0.0, 1.0)),
        BoneFrame(name="頭", frame=15, rotation=(0.1830127, 0.0, 0.0, 0.9830127)),
        BoneFrame(name="左腕", frame=20, rotation=(0.0, 0.258819, 0.0, 0.9659258)),
    ]
    motion.morph_frames = [
        MorphFrame(name="あ", frame=0, weight=0.0),
        MorphFrame(name="あ", frame=10, weight=0.85),
        MorphFrame(name="まばたき", frame=12, weight=1.0),
    ]
    return motion


def build_wav(
    path: Path,
    *,
    seconds: float = 2.0,
    bpm: float = 120.0,
    sample_rate: int = 22050,
) -> Path:
    """Write a click track: a short percussive burst on every beat.

    Beat detection then has something real to find, so the BPM analyzer is
    tested rather than merely called.
    """

    total = int(seconds * sample_rate)
    beat_period = 60.0 / bpm
    samples = bytearray()
    for i in range(total):
        t = i / sample_rate
        phase = t % beat_period
        # Exponentially decaying 1 kHz burst at each beat onset.
        envelope = math.exp(-phase * 40.0)
        value = math.sin(2 * math.pi * 1000.0 * t) * envelope * 0.8
        samples += struct.pack("<h", int(max(-1.0, min(1.0, value)) * 32000))

    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(bytes(samples))
    return path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def pmx_bytes() -> bytes:
    return build_pmx()


@pytest.fixture
def pmx_file(tmp_path: Path) -> Path:
    path = tmp_path / "model.pmx"
    path.write_bytes(build_pmx())
    return path


@pytest.fixture
def tall_pmx_file(tmp_path: Path) -> Path:
    """A model 1.4x the reference height -- retargeting must rescale for it."""
    path = tmp_path / "tall.pmx"
    path.write_bytes(build_pmx("背の高いモデル", scale=1.4))
    return path


@pytest.fixture
def pmm_file(tmp_path: Path) -> Path:
    path = tmp_path / "project.pmm"
    path.write_bytes(build_pmm(["C:\\MMD\\UserFile\\Model\\miku.pmx"]))
    return path


@pytest.fixture
def motion() -> VmdMotion:
    return build_motion()


@pytest.fixture
def wav_file(tmp_path: Path) -> Path:
    return build_wav(tmp_path / "click.wav")
