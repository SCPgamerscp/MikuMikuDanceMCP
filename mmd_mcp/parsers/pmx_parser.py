"""PMX model (.pmx) structural parser.

We read everything needed for *motion* work -- header, bones (name, parent,
position, flags, IK chains) and morphs (name, panel, category) -- and skip the
heavy mesh payload (vertices/faces/textures) by walking it with the correct
strides. This keeps a 60 MB model parse in the tens of milliseconds while
still landing exactly on the bone section.

Supported: PMX 2.0 and 2.1. PMD (the older format) is detected and reported
with a clear error rather than mis-parsed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .binary_io import BinaryReader

PMX_SIGNATURE = b"PMX "
PMD_SIGNATURE = b"Pmd"

# Bone flag bits (PMX spec)
BONE_FLAG_TAIL_IS_BONE = 0x0001
BONE_FLAG_ROTATABLE = 0x0002
BONE_FLAG_TRANSLATABLE = 0x0004
BONE_FLAG_VISIBLE = 0x0008
BONE_FLAG_OPERABLE = 0x0010
BONE_FLAG_IK = 0x0020
BONE_FLAG_ADD_LOCAL = 0x0080
BONE_FLAG_ADD_ROTATION = 0x0100
BONE_FLAG_ADD_TRANSLATION = 0x0200
BONE_FLAG_FIXED_AXIS = 0x0400
BONE_FLAG_LOCAL_AXIS = 0x0800
BONE_FLAG_AFTER_PHYSICS = 0x1000
BONE_FLAG_EXTERNAL_PARENT = 0x2000

MORPH_PANEL_NAMES = {
    0: "system",
    1: "eyebrow",   # 眉
    2: "eye",       # 目
    3: "mouth",     # 口
    4: "other",     # その他
}

MORPH_TYPE_NAMES = {
    0: "group",
    1: "vertex",
    2: "bone",
    3: "uv",
    4: "uv_ex1",
    5: "uv_ex2",
    6: "uv_ex3",
    7: "uv_ex4",
    8: "material",
    9: "flip",
    10: "impulse",
}


@dataclass(slots=True)
class PmxIKLink:
    bone_index: int
    has_limit: bool = False
    limit_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    limit_max: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(slots=True)
class PmxBone:
    index: int
    name: str
    name_en: str = ""
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    parent_index: int = -1
    layer: int = 0
    flags: int = 0
    tail_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tail_bone_index: int = -1
    # IK
    ik_target_index: int = -1
    ik_loop_count: int = 0
    ik_limit_radian: float = 0.0
    ik_links: list[PmxIKLink] = field(default_factory=list)
    # append (付与) parent
    append_parent_index: int = -1
    append_ratio: float = 0.0

    @property
    def is_ik(self) -> bool:
        return bool(self.flags & BONE_FLAG_IK)

    @property
    def is_rotatable(self) -> bool:
        return bool(self.flags & BONE_FLAG_ROTATABLE)

    @property
    def is_translatable(self) -> bool:
        return bool(self.flags & BONE_FLAG_TRANSLATABLE)

    @property
    def is_visible(self) -> bool:
        return bool(self.flags & BONE_FLAG_VISIBLE)


@dataclass(slots=True)
class PmxMorph:
    index: int
    name: str
    name_en: str = ""
    panel: int = 4
    morph_type: int = 1
    offset_count: int = 0

    @property
    def panel_name(self) -> str:
        return MORPH_PANEL_NAMES.get(self.panel, "other")

    @property
    def type_name(self) -> str:
        return MORPH_TYPE_NAMES.get(self.morph_type, "unknown")


@dataclass(slots=True)
class PmxHeader:
    version: float = 2.0
    encoding: str = "utf-16-le"
    additional_uv_count: int = 0
    vertex_index_size: int = 4
    texture_index_size: int = 1
    material_index_size: int = 1
    bone_index_size: int = 2
    morph_index_size: int = 1
    rigidbody_index_size: int = 2


@dataclass(slots=True)
class PmxModel:
    name: str = ""
    name_en: str = ""
    comment: str = ""
    comment_en: str = ""
    header: PmxHeader = field(default_factory=PmxHeader)
    bones: list[PmxBone] = field(default_factory=list)
    morphs: list[PmxMorph] = field(default_factory=list)
    vertex_count: int = 0
    face_count: int = 0
    material_count: int = 0
    rigidbody_count: int = 0
    joint_count: int = 0
    source_path: Path | None = None

    # ------------------------------------------------------------- accessors
    def bone_by_name(self, name: str) -> PmxBone | None:
        for b in self.bones:
            if b.name == name or b.name_en == name:
                return b
        return None

    def bone_names(self) -> list[str]:
        return [b.name for b in self.bones]

    def morph_names(self) -> list[str]:
        return [m.name for m in self.morphs]

    def ik_bones(self) -> list[PmxBone]:
        return [b for b in self.bones if b.is_ik]

    def children_of(self, bone: PmxBone | int) -> list[PmxBone]:
        idx = bone if isinstance(bone, int) else bone.index
        return [b for b in self.bones if b.parent_index == idx]

    def bone_length(self, name_a: str, name_b: str) -> float | None:
        """Euclidean distance between two bones (used by retargeting)."""
        a, b = self.bone_by_name(name_a), self.bone_by_name(name_b)
        if a is None or b is None:
            return None
        return sum((a.position[i] - b.position[i]) ** 2 for i in range(3)) ** 0.5

    def height_estimate(self) -> float:
        """Rough model height in MMD units (used for scale retargeting)."""
        if not self.bones:
            return 0.0
        ys = [b.position[1] for b in self.bones]
        return max(ys) - min(ys)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "name_en": self.name_en,
            "pmx_version": self.header.version,
            "bone_count": len(self.bones),
            "morph_count": len(self.morphs),
            "ik_bone_count": len(self.ik_bones()),
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "material_count": self.material_count,
            "rigidbody_count": self.rigidbody_count,
            "joint_count": self.joint_count,
            "height_estimate": round(self.height_estimate(), 3),
            "source_path": str(self.source_path) if self.source_path else None,
        }


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _read_header(reader: BinaryReader) -> tuple[PmxHeader, str]:
    sig = reader.read_bytes(4)
    if sig[:3] == PMD_SIGNATURE:
        raise ValueError(
            "This is a PMD file, not PMX. Convert it with PMXEditor first "
            "(File > Save as PMX)."
        )
    if sig != PMX_SIGNATURE:
        raise ValueError(f"Not a PMX file: signature was {sig!r}")

    version = reader.read_f32()
    globals_count = reader.read_u8()
    raw_globals = list(reader.read_bytes(globals_count))
    while len(raw_globals) < 8:
        raw_globals.append(0)

    encoding = "utf-16-le" if raw_globals[0] == 0 else "utf-8"
    header = PmxHeader(
        version=round(version, 2),
        encoding=encoding,
        additional_uv_count=raw_globals[1],
        vertex_index_size=raw_globals[2] or 4,
        texture_index_size=raw_globals[3] or 1,
        material_index_size=raw_globals[4] or 1,
        bone_index_size=raw_globals[5] or 2,
        morph_index_size=raw_globals[6] or 1,
        rigidbody_index_size=raw_globals[7] or 2,
    )
    return header, encoding


def _skip_vertices(reader: BinaryReader, h: PmxHeader) -> int:
    count = reader.read_i32()
    bis = h.bone_index_size
    for _ in range(count):
        # position(3) + normal(3) + uv(2) floats
        reader.skip(4 * 8)
        reader.skip(16 * h.additional_uv_count)
        weight_type = reader.read_u8()
        if weight_type == 0:      # BDEF1
            reader.skip(bis)
        elif weight_type == 1:    # BDEF2
            reader.skip(bis * 2 + 4)
        elif weight_type == 2:    # BDEF4
            reader.skip(bis * 4 + 16)
        elif weight_type == 3:    # SDEF
            reader.skip(bis * 2 + 4 + 36)
        elif weight_type == 4:    # QDEF (PMX 2.1)
            reader.skip(bis * 4 + 16)
        else:
            raise ValueError(f"Unknown vertex weight type {weight_type}")
        reader.skip(4)            # edge scale
    return count


def _skip_faces(reader: BinaryReader, h: PmxHeader) -> int:
    index_count = reader.read_i32()
    reader.skip(index_count * h.vertex_index_size)
    return index_count // 3


def _skip_textures(reader: BinaryReader, encoding: str) -> int:
    count = reader.read_i32()
    for _ in range(count):
        reader.read_text(encoding)
    return count


def _skip_materials(reader: BinaryReader, h: PmxHeader, encoding: str) -> int:
    count = reader.read_i32()
    for _ in range(count):
        reader.read_text(encoding)          # name
        reader.read_text(encoding)          # name_en
        reader.skip(4 * 4)                  # diffuse
        reader.skip(4 * 3 + 4)              # specular + power
        reader.skip(4 * 3)                  # ambient
        reader.skip(1)                      # draw flags
        reader.skip(4 * 4 + 4)              # edge color + edge size
        reader.skip(h.texture_index_size)   # texture
        reader.skip(h.texture_index_size)   # sphere texture
        reader.skip(1)                      # sphere mode
        shared_toon = reader.read_u8()
        reader.skip(1 if shared_toon else h.texture_index_size)
        reader.read_text(encoding)          # memo
        reader.skip(4)                      # face count
    return count


def _read_bones(reader: BinaryReader, h: PmxHeader, encoding: str) -> list[PmxBone]:
    count = reader.read_i32()
    bis = h.bone_index_size
    bones: list[PmxBone] = []
    for i in range(count):
        name = reader.read_text(encoding)
        name_en = reader.read_text(encoding)
        pos = reader.read_vec(3)
        parent = reader.read_index(bis)
        layer = reader.read_i32()
        flags = reader.read_u16()

        bone = PmxBone(
            index=i,
            name=name,
            name_en=name_en,
            position=(pos[0], pos[1], pos[2]),
            parent_index=parent,
            layer=layer,
            flags=flags,
        )

        if flags & BONE_FLAG_TAIL_IS_BONE:
            bone.tail_bone_index = reader.read_index(bis)
        else:
            off = reader.read_vec(3)
            bone.tail_offset = (off[0], off[1], off[2])

        if flags & (BONE_FLAG_ADD_ROTATION | BONE_FLAG_ADD_TRANSLATION):
            bone.append_parent_index = reader.read_index(bis)
            bone.append_ratio = reader.read_f32()

        if flags & BONE_FLAG_FIXED_AXIS:
            reader.skip(12)
        if flags & BONE_FLAG_LOCAL_AXIS:
            reader.skip(24)
        if flags & BONE_FLAG_EXTERNAL_PARENT:
            reader.skip(4)

        if flags & BONE_FLAG_IK:
            bone.ik_target_index = reader.read_index(bis)
            bone.ik_loop_count = reader.read_i32()
            bone.ik_limit_radian = reader.read_f32()
            link_count = reader.read_i32()
            for _ in range(link_count):
                link_index = reader.read_index(bis)
                has_limit = reader.read_u8() != 0
                link = PmxIKLink(bone_index=link_index, has_limit=has_limit)
                if has_limit:
                    lo = reader.read_vec(3)
                    hi = reader.read_vec(3)
                    link.limit_min = (lo[0], lo[1], lo[2])
                    link.limit_max = (hi[0], hi[1], hi[2])
                bone.ik_links.append(link)

        bones.append(bone)
    return bones


def _read_morphs(reader: BinaryReader, h: PmxHeader, encoding: str) -> list[PmxMorph]:
    count = reader.read_i32()
    morphs: list[PmxMorph] = []
    for i in range(count):
        name = reader.read_text(encoding)
        name_en = reader.read_text(encoding)
        panel = reader.read_u8()
        morph_type = reader.read_u8()
        offset_count = reader.read_i32()

        morphs.append(
            PmxMorph(
                index=i,
                name=name,
                name_en=name_en,
                panel=panel,
                morph_type=morph_type,
                offset_count=offset_count,
            )
        )

        # Skip the offset payload with the right stride per morph type.
        if morph_type == 0:      # group
            stride = h.morph_index_size + 4
        elif morph_type == 1:    # vertex
            stride = h.vertex_index_size + 12
        elif morph_type == 2:    # bone
            stride = h.bone_index_size + 12 + 16
        elif 3 <= morph_type <= 7:  # uv variants
            stride = h.vertex_index_size + 16
        elif morph_type == 8:    # material
            stride = h.material_index_size + 1 + 16 + 12 + 4 + 12 + 16 + 4 + 16 + 16 + 16
        elif morph_type == 9:    # flip
            stride = h.morph_index_size + 4
        elif morph_type == 10:   # impulse
            stride = h.rigidbody_index_size + 1 + 24
        else:
            raise ValueError(f"Unknown morph type {morph_type} in morph {name!r}")
        reader.skip(stride * offset_count)
    return morphs


def _skip_display_frames(reader: BinaryReader, h: PmxHeader, encoding: str) -> None:
    count = reader.read_i32()
    for _ in range(count):
        reader.read_text(encoding)
        reader.read_text(encoding)
        reader.skip(1)                 # special flag
        element_count = reader.read_i32()
        for _ in range(element_count):
            target = reader.read_u8()
            reader.skip(h.bone_index_size if target == 0 else h.morph_index_size)


def parse_pmx(data: bytes, source: Path | None = None, *, bones_only: bool = False) -> PmxModel:
    """Parse PMX bytes.

    ``bones_only=True`` stops right after the morph section, skipping
    rigid bodies and joints (slightly faster, all motion work needs is bones).
    """
    reader = BinaryReader(data)
    header, encoding = _read_header(reader)

    model = PmxModel(header=header, source_path=source)
    model.name = reader.read_text(encoding)
    model.name_en = reader.read_text(encoding)
    model.comment = reader.read_text(encoding)
    model.comment_en = reader.read_text(encoding)

    model.vertex_count = _skip_vertices(reader, header)
    model.face_count = _skip_faces(reader, header)
    _skip_textures(reader, encoding)
    model.material_count = _skip_materials(reader, header, encoding)
    model.bones = _read_bones(reader, header, encoding)
    model.morphs = _read_morphs(reader, header, encoding)

    if bones_only or reader.eof():
        return model

    try:
        _skip_display_frames(reader, header, encoding)
        model.rigidbody_count = reader.read_i32()
        # Rigid body stride is fixed at 83 bytes + 2 names.
        for _ in range(model.rigidbody_count):
            reader.read_text(encoding)
            reader.read_text(encoding)
            reader.skip(header.bone_index_size)
            reader.skip(1 + 2 + 1)          # group, no-collision mask, shape
            reader.skip(12 + 12 + 12)       # size, position, rotation
            reader.skip(4 * 5)              # mass, damping x2, restitution, friction
            reader.skip(1)                  # physics mode
        model.joint_count = reader.read_i32()
    except EOFError:
        # Trailing sections are optional in practice; bones/morphs are what matter.
        pass

    return model


def read_pmx(path: str | os.PathLike[str], *, bones_only: bool = False) -> PmxModel:
    p = Path(path)
    return parse_pmx(p.read_bytes(), source=p, bones_only=bones_only)


def read_pmx_header(path: str | os.PathLike[str]) -> dict:
    """Cheap header-only read used by the asset indexer."""
    p = Path(path)
    with p.open("rb") as fh:
        chunk = fh.read(8192)
    reader = BinaryReader(chunk)
    header, encoding = _read_header(reader)
    try:
        name = reader.read_text(encoding)
        name_en = reader.read_text(encoding)
    except EOFError:  # pragma: no cover - absurdly long comment blocks
        name, name_en = "", ""
    return {
        "path": str(p),
        "version": header.version,
        "encoding": encoding,
        "name": name,
        "name_en": name_en,
        "size_bytes": p.stat().st_size,
    }
