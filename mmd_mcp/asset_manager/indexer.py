"""SQLite index of the user's local PMX / VMD / MME asset library.

Indexing is incremental (mtime + size are the change signal), so a rescan of a
50 000-file library after adding one model takes well under a second.

Note the hard rule from the spec: the index exists to let the LLM *find*
things, but the user's explicit instruction always wins over search ranking.
:func:`search` therefore returns ranked matches and never auto-selects.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

from ..config import Config, get_config

ASSET_EXTENSIONS: dict[str, str] = {
    ".pmx": "model",
    ".pmd": "model",
    ".vmd": "motion",
    ".vpd": "pose",
    ".pmm": "project",
    ".x": "accessory",
    ".fx": "effect",
    ".emm": "effect_config",
    ".wav": "audio",
    ".mp3": "audio",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    path          TEXT UNIQUE NOT NULL,
    name          TEXT NOT NULL,
    kind          TEXT NOT NULL,
    extension     TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL,
    mtime         REAL NOT NULL,
    display_name  TEXT,
    display_name_en TEXT,
    folder        TEXT,
    metadata_json TEXT,
    thumbnail     TEXT,
    indexed_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assets_kind ON assets(kind);
CREATE INDEX IF NOT EXISTS idx_assets_name ON assets(name);
CREATE INDEX IF NOT EXISTS idx_assets_folder ON assets(folder);
"""


@dataclass(slots=True)
class AssetRecord:
    """One indexed asset."""

    path: str
    name: str
    kind: str
    extension: str
    size_bytes: int
    mtime: float
    display_name: str = ""
    display_name_en: str = ""
    folder: str = ""
    metadata: dict = field(default_factory=dict)
    thumbnail: str | None = None
    score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "name": self.name,
            "kind": self.kind,
            "extension": self.extension,
            "size_mb": round(self.size_bytes / 1048576.0, 2),
            "display_name": self.display_name,
            "display_name_en": self.display_name_en,
            "folder": self.folder,
            "metadata": self.metadata,
            "thumbnail": self.thumbnail,
            "match_score": round(self.score, 3),
        }


@dataclass(slots=True)
class IndexStats:
    scanned: int = 0
    added: int = 0
    updated: int = 0
    removed: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict:
        return {
            "scanned": self.scanned,
            "added": self.added,
            "updated": self.updated,
            "removed": self.removed,
            "unchanged": self.skipped,
            "error_count": len(self.errors),
            "errors": self.errors[:20],
            "elapsed_sec": round(self.elapsed_sec, 2),
        }


@contextmanager
def open_db(config: Config | None = None) -> Iterator[sqlite3.Connection]:
    """Open (and lazily create) the asset index database."""
    cfg = config or get_config()
    db_path = cfg.assets.index_db or (cfg.workspace.root / ".cache" / "assets.sqlite3")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------

def extract_metadata(path: Path, kind: str) -> tuple[str, str, dict]:
    """Best-effort ``(display_name, display_name_en, metadata)`` for one file."""
    try:
        if kind == "model" and path.suffix.lower() == ".pmx":
            from ..parsers.pmx_parser import read_pmx_header

            header = read_pmx_header(path)
            return (
                header.get("name", ""),
                header.get("name_en", ""),
                {"pmx_version": header.get("version")},
            )
        if kind == "motion":
            from ..parsers.vmd_parser import read_vmd

            # Only parse small VMDs eagerly; huge dance data can wait.
            if path.stat().st_size <= 12 * 1024 * 1024:
                motion = read_vmd(path)
                return (
                    motion.model_name,
                    "",
                    {
                        "max_frame": motion.max_frame,
                        "duration_sec": round(motion.duration_seconds(), 2),
                        "bone_count": len(motion.bone_names),
                        "morph_count": len(motion.morph_names),
                        "has_camera": bool(motion.camera_frames),
                        "bones": motion.bone_names[:40],
                    },
                )
            return "", "", {"note": "large file - metadata deferred"}
        if kind == "project":
            from ..parsers.pmm_parser import read_pmm

            project = read_pmm(path)
            return (
                "",
                "",
                {
                    "model_count": project.model_count,
                    "models": [m.name for m in project.models][:20],
                    "output_resolution": [project.output_width, project.output_height],
                },
            )
    except Exception as exc:
        return "", "", {"parse_error": f"{type(exc).__name__}: {exc}"}
    return "", "", {}


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------

def iter_asset_files(
    roots: Sequence[Path],
    *,
    extensions: Sequence[str] | None = None,
    max_depth: int = 12,
) -> Iterator[Path]:
    """Walk *roots* yielding files with a known asset extension."""
    wanted = {e.lower() for e in (extensions or ASSET_EXTENSIONS)}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            if len(Path(dirpath).parts) - base_depth >= max_depth:
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if not d.startswith((".", "__"))]
            for filename in filenames:
                if Path(filename).suffix.lower() in wanted:
                    yield Path(dirpath) / filename


def build_index(
    config: Config | None = None,
    *,
    roots: Sequence[Path] | None = None,
    full_rescan: bool = False,
    extract_meta: bool = True,
    progress_callback=None,
) -> IndexStats:
    """(Re)build the SQLite index. Incremental unless *full_rescan*."""
    cfg = config or get_config()
    scan_roots = list(roots) if roots else list(cfg.assets.library_roots)
    stats_out = IndexStats()
    started = time.time()

    with open_db(cfg) as conn:
        if full_rescan:
            conn.execute("DELETE FROM assets")

        existing = {
            row["path"]: (row["mtime"], row["size_bytes"])
            for row in conn.execute("SELECT path, mtime, size_bytes FROM assets")
        }
        seen: set[str] = set()

        for file_path in iter_asset_files(scan_roots):
            stats_out.scanned += 1
            key = str(file_path)
            seen.add(key)

            try:
                stat = file_path.stat()
            except OSError as exc:
                stats_out.errors.append(f"{key}: {exc}")
                continue

            previous = existing.get(key)
            if previous and abs(previous[0] - stat.st_mtime) < 1e-6 and previous[1] == stat.st_size:
                stats_out.skipped += 1
                continue

            kind = ASSET_EXTENSIONS.get(file_path.suffix.lower(), "other")
            display, display_en, metadata = (
                extract_metadata(file_path, kind) if extract_meta else ("", "", {})
            )

            conn.execute(
                """INSERT INTO assets
                   (path, name, kind, extension, size_bytes, mtime, display_name,
                    display_name_en, folder, metadata_json, thumbnail, indexed_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(path) DO UPDATE SET
                     name=excluded.name, kind=excluded.kind, size_bytes=excluded.size_bytes,
                     mtime=excluded.mtime, display_name=excluded.display_name,
                     display_name_en=excluded.display_name_en,
                     metadata_json=excluded.metadata_json, indexed_at=excluded.indexed_at""",
                (
                    key,
                    file_path.stem,
                    kind,
                    file_path.suffix.lower(),
                    stat.st_size,
                    stat.st_mtime,
                    display,
                    display_en,
                    str(file_path.parent),
                    json.dumps(metadata, ensure_ascii=False),
                    None,
                    time.time(),
                ),
            )
            if previous:
                stats_out.updated += 1
            else:
                stats_out.added += 1

            if progress_callback and stats_out.scanned % 100 == 0:
                progress_callback(stats_out.scanned, key)

        # Prune files that disappeared from disk.
        stale = [p for p in existing if p not in seen]
        for path in stale:
            conn.execute("DELETE FROM assets WHERE path = ?", (path,))
        stats_out.removed = len(stale)

    stats_out.elapsed_sec = time.time() - started
    return stats_out


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

def _row_to_record(row: sqlite3.Row) -> AssetRecord:
    try:
        metadata = json.loads(row["metadata_json"] or "{}")
    except json.JSONDecodeError:
        metadata = {}
    return AssetRecord(
        path=row["path"],
        name=row["name"],
        kind=row["kind"],
        extension=row["extension"],
        size_bytes=row["size_bytes"],
        mtime=row["mtime"],
        display_name=row["display_name"] or "",
        display_name_en=row["display_name_en"] or "",
        folder=row["folder"] or "",
        metadata=metadata,
        thumbnail=row["thumbnail"],
    )


def _score(record: AssetRecord, query: str) -> float:
    """Rank a match. Exact/prefix hits beat substring hits.

    Deliberately simple and CJK-safe: FTS5's unicode61 tokenizer splits
    Japanese poorly, so substring scoring is more reliable here than BM25.
    """
    q = query.strip().lower()
    if not q:
        return 0.0
    fields = (
        (record.name.lower(), 1.0),
        (record.display_name.lower(), 0.95),
        (record.display_name_en.lower(), 0.9),
        (record.folder.lower(), 0.5),
    )
    best = 0.0
    for text, weight in fields:
        if not text:
            continue
        if text == q:
            best = max(best, 1.0 * weight)
        elif text.startswith(q):
            best = max(best, 0.85 * weight)
        elif q in text:
            best = max(best, 0.6 * weight)
    return best


def search(
    query: str = "",
    *,
    kind: str | None = None,
    limit: int = 25,
    config: Config | None = None,
) -> list[AssetRecord]:
    """Search the index by substring across name/display name/folder."""
    cfg = config or get_config()
    clean = query.strip()

    with open_db(cfg) as conn:
        params: list = []
        sql = "SELECT * FROM assets WHERE 1=1"
        if clean:
            sql += (
                " AND (name LIKE ? OR display_name LIKE ? "
                "OR display_name_en LIKE ? OR path LIKE ?)"
            )
            like = f"%{clean}%"
            params += [like, like, like, like]
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY mtime DESC LIMIT ?"
        params.append(max(limit * 4, limit))

        records = [_row_to_record(r) for r in conn.execute(sql, params)]

    if clean:
        for record in records:
            record.score = _score(record, clean)
        records.sort(key=lambda r: (-r.score, -r.mtime))
    return records[:limit]


def get_by_path(path: str, config: Config | None = None) -> AssetRecord | None:
    with open_db(config) as conn:
        row = conn.execute("SELECT * FROM assets WHERE path = ?", (str(path),)).fetchone()
        return _row_to_record(row) if row else None


def stats(config: Config | None = None) -> dict:
    """Library composition summary."""
    with open_db(config) as conn:
        by_kind = {
            row["kind"]: row["n"]
            for row in conn.execute("SELECT kind, COUNT(*) AS n FROM assets GROUP BY kind")
        }
        total = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(size_bytes), 0) AS b FROM assets"
        ).fetchone()
        newest = conn.execute(
            "SELECT path, indexed_at FROM assets ORDER BY indexed_at DESC LIMIT 1"
        ).fetchone()

    return {
        "total_assets": total["n"],
        "total_size_gb": round(total["b"] / 1073741824.0, 3),
        "by_kind": by_kind,
        "last_indexed": (
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(newest["indexed_at"]))
            if newest else None
        ),
    }


def clear_index(config: Config | None = None) -> int:
    with open_db(config) as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM assets").fetchone()["n"]
        conn.execute("DELETE FROM assets")
    return count
