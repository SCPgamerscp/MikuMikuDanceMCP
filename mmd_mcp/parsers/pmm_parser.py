"""MMD project file (.pmm) inspection and safe binary patching.

Reality check: the .pmm layout is **not** an published spec. It is a raw dump
of MMD's internal editor state and its section sizes shift with the number of
bones/morphs in each loaded model. Fully re-serializing an arbitrary .pmm from
a parsed tree is therefore a known way to corrupt a user's project.

So this module takes the conservative route that the design doc calls for
("PMM binary direct manipulation" + "automatic backup"):

* :func:`read_pmm`  -- parse the reliably-positioned prologue (magic, version,
  output resolution, model table with names and on-disk paths) and expose the
  raw bytes for everything else.
* :func:`patch_pmm` -- byte-level, length-preserving edits at known offsets
  (e.g. repointing a model file path, changing output size), always writing a
  timestamped ``.bak`` first.

Anything that would need a full rewrite is deliberately routed through the
GUI automation layer instead, which is lossless because MMD itself saves.
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .binary_io import BinaryReader, decode_fixed, encode_fixed

PMM_MAGIC_PREFIX = b"Polygon Movie maker"
#: Known-good magic strings, newest first.
PMM_MAGICS = (
    b"Polygon Movie maker 0002\x00",
    b"Polygon Movie maker 0001\x00",
)
MAGIC_SIZE = 30
MODEL_NAME_SIZE = 20
MODEL_PATH_SIZE = 256


@dataclass(slots=True)
class PmmModel:
    """One model entry in the project's model table."""

    index: int
    name: str
    name_en: str = ""
    path: str = ""
    #: Absolute byte offset of the path field, so it can be patched in place.
    path_offset: int = -1
    keyframe_editor_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "name_en": self.name_en,
            "path": self.path,
            "exists": bool(self.path) and Path(self.path).exists(),
        }


@dataclass(slots=True)
class PmmProject:
    """A parsed .pmm project (prologue decoded, remainder kept as bytes)."""

    magic: str = "Polygon Movie maker 0002"
    output_width: int = 1920
    output_height: int = 1080
    keyframe_editor_width: int = 0
    view_angle: float = 30.0
    models: list[PmmModel] = field(default_factory=list)
    raw: bytes = b""
    source_path: Path | None = None
    #: Offset where the model table begins; everything after is opaque.
    model_table_offset: int = -1
    parse_warnings: list[str] = field(default_factory=list)

    @property
    def model_count(self) -> int:
        return len(self.models)

    def model_by_name(self, name: str) -> PmmModel | None:
        for m in self.models:
            if m.name == name or m.name_en == name:
                return m
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "magic": self.magic,
            "output_resolution": [self.output_width, self.output_height],
            "view_angle": self.view_angle,
            "model_count": self.model_count,
            "models": [m.to_dict() for m in self.models],
            "file_size_bytes": len(self.raw),
            "source_path": str(self.source_path) if self.source_path else None,
            "parse_warnings": self.parse_warnings,
            "note": (
                "Sections after the model table are intentionally left opaque. "
                "Use patch_pmm() for in-place edits, or drive MMD's own "
                "File > Save via the win32_gui layer for structural changes."
            ),
        }


def _looks_like_path(text: str) -> bool:
    return bool(text) and ("\\" in text or "/" in text) and "." in text


def parse_pmm(data: bytes, source: Path | None = None) -> PmmProject:
    """Parse the trustworthy prologue of a .pmm file."""
    if not data.startswith(PMM_MAGIC_PREFIX):
        raise ValueError(
            f"Not a PMM project file: expected magic starting with "
            f"{PMM_MAGIC_PREFIX!r}, got {data[:20]!r}"
        )

    reader = BinaryReader(data)
    magic = reader.read_fixed_str(MAGIC_SIZE)
    project = PmmProject(magic=magic, raw=data, source_path=source)

    try:
        project.output_width = reader.read_i32()
        project.output_height = reader.read_i32()
        project.keyframe_editor_width = reader.read_i32()
        project.view_angle = reader.read_f32()
        reader.skip(1)          # is_edit_camera_light_accessory
        reader.skip(1)          # is_camera_mode

        # Panel-open booleans + panel widths differ across MMD builds; the model
        # count is the next i32 that yields a sane value, so probe forward.
        project.model_table_offset, model_count = _find_model_count(reader, data)
        reader.seek(project.model_table_offset + 4)

        for i in range(model_count):
            reader.read_u8()                     # per-model index number
            name = reader.read_text_pmm()
            name_en = reader.read_text_pmm()
            path_offset = reader.pos
            path = reader.read_fixed_str(MODEL_PATH_SIZE)
            project.models.append(
                PmmModel(
                    index=i,
                    name=name,
                    name_en=name_en,
                    path=path,
                    path_offset=path_offset,
                )
            )
            # The remainder of each model record (bone/morph/frame tables) has a
            # data-dependent length, so stop decoding after the first record and
            # fall back to a scan for the rest.
            if i == 0 and model_count > 1:
                project.parse_warnings.append(
                    "Only the first model record was decoded structurally; "
                    "remaining models were recovered by signature scan."
                )
                project.models.extend(_scan_models(data, start=reader.pos, first_index=1))
                break
    except (EOFError, ValueError, UnicodeDecodeError) as exc:
        project.parse_warnings.append(f"Structural parse stopped early: {exc}")
        if not project.models:
            project.models = _scan_models(data, start=MAGIC_SIZE, first_index=0)
            project.parse_warnings.append("Model table recovered by signature scan.")

    return project


def _find_model_count(reader: BinaryReader, data: bytes, max_probe: int = 64) -> tuple[int, int]:
    """Locate the model-count u32 by probing forward for a plausible value."""
    start = reader.pos
    for offset in range(start, min(start + max_probe, len(data) - 4)):
        candidate = int.from_bytes(data[offset : offset + 4], "little", signed=True)
        if 0 <= candidate <= 999:
            # Sanity check: a valid table has a decodable name right after.
            probe = BinaryReader(data, offset + 4)
            try:
                probe.read_u8()
                name = probe.read_text_pmm()
                if candidate == 0 or name:
                    return offset, candidate
            except (EOFError, UnicodeDecodeError):
                continue
    raise ValueError("Could not locate the PMM model table")


def _scan_models(data: bytes, start: int, first_index: int) -> list[PmmModel]:
    """Recover model paths by scanning for embedded .pmx/.pmd path strings."""
    found: list[PmmModel] = []
    needles = (b".pmx\x00", b".pmd\x00", b".PMX\x00", b".PMD\x00")
    pos = start
    seen: set[str] = set()
    while pos < len(data):
        hits = [(data.find(n, pos), n) for n in needles]
        hits = [(i, n) for i, n in hits if i >= 0]
        if not hits:
            break
        idx, needle = min(hits)
        end = idx + len(needle) - 1
        # Walk backwards to the start of the NUL-terminated string.
        begin = end
        while begin > 0 and data[begin - 1] not in (0x00,) and end - begin < MODEL_PATH_SIZE:
            begin -= 1
        text = decode_fixed(data[begin:end])
        if _looks_like_path(text) and text not in seen:
            seen.add(text)
            found.append(
                PmmModel(
                    index=first_index + len(found),
                    name=Path(text).stem,
                    path=text,
                    path_offset=begin,
                )
            )
        pos = end + 1
    return found


# BinaryReader gets a PMM-specific length-prefixed string reader.
def _read_text_pmm(self: BinaryReader) -> str:
    """PMM strings are u8-length prefixed Shift-JIS."""
    length = self.read_u8()
    if length == 0:
        return ""
    return decode_fixed(self.read_bytes(length))


BinaryReader.read_text_pmm = _read_text_pmm  # type: ignore[attr-defined]


def read_pmm(path: str | os.PathLike[str]) -> PmmProject:
    p = Path(path)
    return parse_pmm(p.read_bytes(), source=p)


# ---------------------------------------------------------------------------
# Patching
# ---------------------------------------------------------------------------

def backup_pmm(path: str | os.PathLike[str], backup_dir: str | os.PathLike[str] | None = None) -> Path:
    """Copy *path* to a timestamped ``.bak`` next to it (or in *backup_dir*)."""
    src = Path(path)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest_dir = Path(backup_dir) if backup_dir else src.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{src.stem}_{stamp}{src.suffix}.bak"
    shutil.copy2(src, dest)
    return dest


def patch_pmm(
    path: str | os.PathLike[str],
    *,
    output_size: tuple[int, int] | None = None,
    model_path_replacements: dict[str, str] | None = None,
    make_backup: bool = True,
    use_sandbox: bool = True,
) -> dict[str, Any]:
    """Apply length-preserving in-place edits to a .pmm project.

    Parameters
    ----------
    output_size:
        New ``(width, height)`` for the render output.
    model_path_replacements:
        Mapping of *existing* model file path -> replacement path. The
        replacement must fit in the original 256-byte field.
    """
    src = Path(path)
    project = read_pmm(src)
    data = bytearray(project.raw)
    changes: list[str] = []

    if output_size is not None:
        width, height = int(output_size[0]), int(output_size[1])
        data[MAGIC_SIZE : MAGIC_SIZE + 4] = width.to_bytes(4, "little", signed=True)
        data[MAGIC_SIZE + 4 : MAGIC_SIZE + 8] = height.to_bytes(4, "little", signed=True)
        changes.append(
            f"output_size {project.output_width}x{project.output_height} -> {width}x{height}"
        )

    for old, new in (model_path_replacements or {}).items():
        target = next((m for m in project.models if m.path == old), None)
        if target is None or target.path_offset < 0:
            raise ValueError(f"Model path not found in project: {old}")
        # Check the *un-truncated* byte length: encode_fixed() would happily
        # trim an over-long path to fit, and a silently shortened model path is
        # a corrupted project the user only discovers when MMD refuses to load.
        if len(new.encode("shift_jis", errors="replace")) >= MODEL_PATH_SIZE:
            raise ValueError(f"Replacement path too long (max {MODEL_PATH_SIZE - 1} bytes): {new}")
        encoded = encode_fixed(new, MODEL_PATH_SIZE)
        data[target.path_offset : target.path_offset + MODEL_PATH_SIZE] = encoded
        changes.append(f"model[{target.index}] path {old} -> {new}")

    if not changes:
        return {"changed": False, "changes": [], "backup": None, "path": str(src)}

    backup = str(backup_pmm(src)) if make_backup else None

    if use_sandbox:
        from ..security import safe_write_bytes

        safe_write_bytes(src, bytes(data), backup=False)
    else:
        src.write_bytes(bytes(data))

    return {"changed": True, "changes": changes, "backup": backup, "path": str(src)}
