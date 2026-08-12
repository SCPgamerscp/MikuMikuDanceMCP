"""Asset catalogue: presentation, thumbnails and compatibility checks.

While :mod:`indexer` owns the database, this module answers the questions an
LLM actually asks: "which of these models can play this motion?", "show me
what's available", "is this VMD a camera motion or a dance?".

The user-instruction-first rule is enforced here in :func:`resolve_asset`:
an explicit path is used verbatim without consulting the index at all, and an
ambiguous name returns *candidates* for the user to choose from rather than
silently picking the top hit.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from ..config import Config, get_config
from ..security import ensure_readable
from . import indexer
from .indexer import AssetRecord


@dataclass(slots=True)
class ResolveResult:
    """Outcome of turning a user's words into a concrete asset path."""

    resolved: str | None = None
    source: str = "none"          # explicit_path | unique_match | ambiguous | not_found
    candidates: list[AssetRecord] = field(default_factory=list)
    message: str = ""

    @property
    def needs_user_choice(self) -> bool:
        return self.source == "ambiguous"

    def to_dict(self) -> dict:
        return {
            "resolved_path": self.resolved,
            "source": self.source,
            "needs_user_choice": self.needs_user_choice,
            "candidate_count": len(self.candidates),
            "candidates": [c.to_dict() for c in self.candidates[:10]],
            "message": self.message,
        }


def resolve_asset(
    reference: str,
    *,
    kind: str | None = None,
    config: Config | None = None,
    max_candidates: int = 10,
) -> ResolveResult:
    """Resolve a user's asset reference to one path.

    Priority, per the spec's "asset instruction first" rule:
      1. If *reference* is an existing path, use it. No search, no override.
      2. Otherwise search the index.
      3. One hit -> use it. Several -> return them and ask the user.
    """
    cfg = config or get_config()
    ref = reference.strip().strip('"').strip("'")

    if not ref:
        return ResolveResult(source="not_found", message="Empty asset reference.")

    candidate_path = Path(ref).expanduser()
    if candidate_path.exists() and candidate_path.is_file():
        try:
            verified = ensure_readable(candidate_path, cfg)
        except PermissionError as exc:
            return ResolveResult(source="not_found", message=str(exc))
        return ResolveResult(
            resolved=str(verified),
            source="explicit_path",
            message=f"Using the exact file you specified: {verified}",
        )

    matches = indexer.search(ref, kind=kind, limit=max_candidates, config=cfg)

    if not matches:
        return ResolveResult(
            source="not_found",
            message=(
                f"No indexed asset matches '{ref}'. Either give a full file path, or "
                "run `index_assets` if your library has changed."
            ),
        )

    exact = [m for m in matches if m.score >= 0.9]
    if len(exact) == 1:
        return ResolveResult(
            resolved=exact[0].path,
            source="unique_match",
            candidates=exact,
            message=f"Matched '{ref}' to {exact[0].path}",
        )
    if len(matches) == 1:
        return ResolveResult(
            resolved=matches[0].path,
            source="unique_match",
            candidates=matches,
            message=f"Matched '{ref}' to {matches[0].path}",
        )

    return ResolveResult(
        source="ambiguous",
        candidates=matches,
        message=(
            f"'{ref}' matches {len(matches)} assets. Ask the user which one they mean "
            "and pass its full path -- do not guess."
        ),
    )


# ---------------------------------------------------------------------------
# Browsing
# ---------------------------------------------------------------------------

def list_models(limit: int = 50, config: Config | None = None) -> list[dict]:
    return [r.to_dict() for r in indexer.search(kind="model", limit=limit, config=config)]


def list_motions(limit: int = 50, config: Config | None = None) -> list[dict]:
    return [r.to_dict() for r in indexer.search(kind="motion", limit=limit, config=config)]


def list_effects(limit: int = 50, config: Config | None = None) -> list[dict]:
    return [r.to_dict() for r in indexer.search(kind="effect", limit=limit, config=config)]


def browse(
    kind: str | None = None,
    *,
    query: str = "",
    limit: int = 30,
    config: Config | None = None,
) -> dict:
    """Catalogue view with a summary line, ready to show a user."""
    records = indexer.search(query, kind=kind, limit=limit, config=config)
    library = indexer.stats(config)

    return {
        "library": library,
        "filter": {"kind": kind, "query": query},
        "result_count": len(records),
        "results": [r.to_dict() for r in records],
        "note": (
            "These are search results only. The user's explicit choice always wins -- "
            "never substitute a different asset than the one they named."
        ),
    }


# ---------------------------------------------------------------------------
# Compatibility
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CompatibilityReport:
    """How well a motion fits a model."""

    model_path: str
    motion_path: str
    matched_bones: list[str] = field(default_factory=list)
    missing_bones: list[str] = field(default_factory=list)
    matched_morphs: list[str] = field(default_factory=list)
    missing_morphs: list[str] = field(default_factory=list)
    needs_retarget: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def bone_coverage(self) -> float:
        total = len(self.matched_bones) + len(self.missing_bones)
        return len(self.matched_bones) / total if total else 0.0

    @property
    def morph_coverage(self) -> float:
        total = len(self.matched_morphs) + len(self.missing_morphs)
        return len(self.matched_morphs) / total if total else 1.0

    @property
    def verdict(self) -> str:
        if self.bone_coverage >= 0.95:
            return "excellent"
        if self.bone_coverage >= 0.8:
            return "good"
        if self.bone_coverage >= 0.5:
            return "needs_retarget"
        return "incompatible"

    def to_dict(self) -> dict:
        return {
            "model_path": self.model_path,
            "motion_path": self.motion_path,
            "verdict": self.verdict,
            "bone_coverage": round(self.bone_coverage, 3),
            "morph_coverage": round(self.morph_coverage, 3),
            "matched_bone_count": len(self.matched_bones),
            "missing_bones": self.missing_bones[:30],
            "missing_morphs": self.missing_morphs[:30],
            "needs_retarget": self.needs_retarget,
            "notes": self.notes,
        }


def check_compatibility(
    model_path: str,
    motion_path: str,
    config: Config | None = None,
) -> CompatibilityReport:
    """Would this .vmd play correctly on this .pmx?"""
    from ..core.bone_names import normalize_bone_name
    from ..parsers.pmx_parser import read_pmx
    from ..parsers.vmd_parser import read_vmd

    cfg = config or get_config()
    model_file = ensure_readable(model_path, cfg)
    motion_file = ensure_readable(motion_path, cfg)

    model = read_pmx(model_file, bones_only=True)
    motion = read_vmd(motion_file)

    report = CompatibilityReport(model_path=str(model_file), motion_path=str(motion_file))

    model_bones = set(model.bone_names())
    model_canonical = {normalize_bone_name(b) or b for b in model_bones}
    for bone in motion.bone_names:
        canonical = normalize_bone_name(bone)
        if bone in model_bones or (canonical and canonical in model_canonical):
            report.matched_bones.append(bone)
        else:
            report.missing_bones.append(bone)

    model_morphs = set(model.morph_names())
    for morph in motion.morph_names:
        (report.matched_morphs if morph in model_morphs else report.missing_morphs).append(morph)

    report.needs_retarget = report.bone_coverage < 0.95

    if report.missing_bones:
        report.notes.append(
            f"{len(report.missing_bones)} motion bone(s) do not exist on this model; "
            "their animation will be ignored. Run `retarget_motion` to remap them."
        )
    if report.missing_morphs:
        report.notes.append(
            f"{len(report.missing_morphs)} morph(s) are missing -- facial animation "
            "will be partially lost."
        )
    if motion.camera_frames and model_bones:
        report.notes.append(
            "This VMD contains camera keyframes; load it as a camera motion, "
            "not as a model motion."
        )
    if not report.notes:
        report.notes.append("Fully compatible -- load and play directly.")

    return report


def find_compatible_motions(
    model_path: str,
    *,
    limit: int = 10,
    min_coverage: float = 0.8,
    config: Config | None = None,
) -> list[dict]:
    """Scan indexed motions for ones that fit *model_path* well.

    Uses the bone list cached in the index, so no VMD is re-parsed.
    """
    from ..core.bone_names import normalize_bone_name
    from ..parsers.pmx_parser import read_pmx

    cfg = config or get_config()
    model = read_pmx(ensure_readable(model_path, cfg), bones_only=True)
    model_canonical = {normalize_bone_name(b) or b for b in model.bone_names()}

    results: list[dict] = []
    for record in indexer.search(kind="motion", limit=500, config=cfg):
        bones = record.metadata.get("bones") or []
        if not bones:
            continue
        matched = sum(
            1 for b in bones if b in model_canonical or (normalize_bone_name(b) or b) in model_canonical
        )
        coverage = matched / len(bones)
        if coverage >= min_coverage:
            entry = record.to_dict()
            entry["bone_coverage"] = round(coverage, 3)
            results.append(entry)

    results.sort(key=lambda r: -r["bone_coverage"])
    return results[:limit]


# ---------------------------------------------------------------------------
# Thumbnails
# ---------------------------------------------------------------------------

def thumbnail_path_for(asset_path: str, config: Config | None = None) -> Path:
    """Deterministic cache filename for one asset's thumbnail.

    The digest must be stable *across processes*: Python's builtin ``hash()``
    is salted per interpreter (PYTHONHASHSEED), so using it here would hand out
    a different filename after every server restart and the thumbnail cache
    would never once hit. blake2b is cheap and stable.
    """
    cfg = config or get_config()
    base = cfg.assets.thumbnail_dir or (cfg.workspace.root / ".cache" / "thumbnails")
    stem = Path(asset_path).stem
    digest = hashlib.blake2b(str(asset_path).encode("utf-8"), digest_size=3).hexdigest()
    return Path(base) / f"{stem}_{digest}.png"


def find_existing_thumbnail(asset_path: str, config: Config | None = None) -> str | None:
    """Look for an artist-provided preview image next to the asset.

    Most distributed MMD models ship a sample/preview image in their folder,
    which is a far better thumbnail than anything we could render headlessly.
    """
    path = Path(asset_path)
    folder = path.parent
    if not folder.exists():
        return None

    stems = [path.stem.lower(), "sample", "preview", "thumbnail", "readme", "image"]
    images = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif"}
    ]
    if not images:
        return None

    for stem in stems:
        for image in images:
            if stem and stem in image.stem.lower():
                return str(image)
    return str(images[0])


def register_thumbnail(asset_path: str, thumbnail: str, config: Config | None = None) -> None:
    with indexer.open_db(config) as conn:
        conn.execute(
            "UPDATE assets SET thumbnail = ? WHERE path = ?", (str(thumbnail), str(asset_path))
        )


def attach_thumbnails(
    records: Sequence[AssetRecord],
    config: Config | None = None,
) -> list[AssetRecord]:
    """Fill in the ``thumbnail`` field for a result set."""
    for record in records:
        if record.thumbnail:
            continue
        found = find_existing_thumbnail(record.path, config)
        if found:
            record.thumbnail = found
            register_thumbnail(record.path, found, config)
    return list(records)
