"""Asset library tools: index, search, resolve, compatibility.

The spec's asset-instruction-first rule lives here in practice: when the user
names a model, :func:`resolve_asset_reference` uses their choice verbatim if it
is a real path, and when a search is ambiguous it **returns the candidates
instead of picking one**.  Guessing which of five Miku models the user meant is
worse than asking.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..asset_manager import catalog, indexer
from ..config import get_config
from ._common import ToolError, ok, progress, resolve_input_path, tool_result

__all__ = [
    "build_asset_index",
    "search_assets",
    "list_assets",
    "resolve_asset_reference",
    "asset_index_stats",
    "check_model_motion_compatibility",
    "find_motions_for_model",
    "inspect_asset",
    "ASSET_TOOLS",
]


@tool_result
def build_asset_index(*, roots: Any = None, full_rescan: bool = False) -> dict:
    """Scan the asset folders and (re)build the searchable index.

    Incremental by default: unchanged files are skipped by mtime+size, so
    re-running on a 50 GB library takes seconds.
    """

    root_list = None
    if roots:
        root_list = [Path(r) for r in ([roots] if isinstance(roots, str) else roots)]

    def cb(scanned: int, current: str) -> None:
        # The indexer cannot know the total up front (it streams os.walk), so we
        # report an open-ended "still working" fraction instead of a real ratio.
        progress("アセット索引作成中", -1.0, f"{scanned} files / {current}")

    stats = indexer.build_index(
        roots=root_list, full_rescan=bool(full_rescan), progress_callback=cb
    )
    payload = stats.to_dict()
    payload["index"] = indexer.stats()
    return ok(**payload)


@tool_result
def search_assets(query: str = "", *, kind: str | None = None, limit: int = 25) -> dict:
    """Search the asset index by name.  ``kind``: model, motion, pose, effect, audio..."""

    records = indexer.search(query, kind=kind, limit=int(limit))
    if not records and not indexer.stats().get("total_assets"):
        raise ToolError(
            "the asset index is empty",
            hint="Call build_asset_index() first, or check assets.search_paths in config.yaml.",
        )
    records = catalog.attach_thumbnails(records)
    return ok(
        query=query,
        kind=kind,
        count=len(records),
        results=[r.to_dict() for r in records],
        kinds_available=sorted(set(indexer.ASSET_EXTENSIONS.values())),
    )


@tool_result
def list_assets(kind: str | None = None, *, query: str = "", limit: int = 30) -> dict:
    """Browse the library, grouped by kind."""

    return ok(**catalog.browse(kind=kind, query=query, limit=int(limit)))


@tool_result
def resolve_asset_reference(reference: str, *, kind: str | None = None) -> dict:
    """Resolve a user's asset reference to one concrete path.

    Returns ``needs_user_choice: true`` with candidates when ambiguous.  Do not
    pick one yourself -- show the list to the user.
    """

    result = catalog.resolve_asset(reference, kind=kind)
    payload = result.to_dict()
    if result.needs_user_choice:
        payload["instruction"] = (
            "Several assets match. Present these candidates to the user and re-call the "
            "original tool with the exact path they choose. Do not guess."
        )
    return ok(**payload)


@tool_result
def asset_index_stats() -> dict:
    """How many assets of each kind are indexed, and when."""

    return ok(**indexer.stats())


@tool_result
def check_model_motion_compatibility(model: str, motion: str) -> dict:
    """Will this motion work on this model?  Reports bone/morph coverage.

    ``model`` and ``motion`` may be either full paths or library names -- both
    are resolved the same way every other tool resolves an asset reference, so
    an ambiguous name comes back as a candidate list rather than a guess.
    """

    # Resolve first.  Without this a bare name like "Miku" is treated as a
    # literal relative path, which the sandbox then rejects with a confusing
    # "outside the workspace" error naming the *current working directory*.
    model_path = resolve_input_path(model, kind="model")
    motion_path = resolve_input_path(motion, kind="motion")
    report = catalog.check_compatibility(str(model_path), str(motion_path))
    payload = report.to_dict()
    payload["advice"] = {
        "excellent": "Load it directly.",
        "good": "Load it directly; a few minor bones are missing.",
        "needs_retarget": "Call retarget_to_model() before using this motion.",
        "incompatible": (
            "Bone names barely overlap. Either the model uses a non-standard rig "
            "(try normalize_name() / suggest_bone_renames) or this is a camera motion."
        ),
    }.get(report.verdict, "")
    return ok(**payload)


@tool_result
def find_motions_for_model(model: str, *, limit: int = 10, min_coverage: float = 0.8) -> dict:
    """Find indexed motions whose bones this model actually has."""

    model_path = resolve_input_path(model, kind="model")
    matches = catalog.find_compatible_motions(
        str(model_path), limit=int(limit), min_coverage=float(min_coverage)
    )
    return ok(model=str(model_path), count=len(matches), matches=matches)


@tool_result
def inspect_asset(path: str) -> dict:
    """Detailed metadata for one asset (bones, morphs, frame count, size)."""

    record = indexer.get_by_path(path)
    if record is None:
        resolved = catalog.resolve_asset(path)
        if not resolved.resolved:
            raise ToolError(
                f"{path!r} is not in the index",
                hint="Call build_asset_index(), or pass a full file path.",
            )
        record = indexer.get_by_path(resolved.resolved)
        if record is None:
            raise ToolError(
                f"no metadata for {resolved.resolved!r}",
                hint=(
                    "The file exists but has not been indexed yet. "
                    "Call build_asset_index() and try again."
                ),
                path=resolved.resolved,
            )

    payload = record.to_dict()
    payload["thumbnail"] = catalog.find_existing_thumbnail(record.path)
    return ok(**payload)


ASSET_TOOLS: dict[str, Any] = {
    "build_asset_index": build_asset_index,
    "search_assets": search_assets,
    "list_assets": list_assets,
    "resolve_asset_reference": resolve_asset_reference,
    "asset_index_stats": asset_index_stats,
    "check_model_motion_compatibility": check_model_motion_compatibility,
    "find_motions_for_model": find_motions_for_model,
    "inspect_asset": inspect_asset,
}
