"""Configuration loading with environment expansion and Auto-Discovery hooks.

The config is intentionally a plain dataclass tree (not Pydantic) so the
parsers/core layers stay dependency-light. Validation is done here, once.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:  # PyYAML is a hard dependency, but keep the import defensive for tooling.
    import yaml
except ImportError:  # pragma: no cover - exercised only in broken installs
    yaml = None  # type: ignore[assignment]

DEFAULT_CONFIG_NAMES = ("config.yaml", "config.yml", "config.json")


def _is_windows_absolute(text: str) -> bool:
    """``C:/MMD``, ``C:\\MMD`` or a UNC ``\\\\server\\share``."""
    if text.startswith("\\\\"):
        return True
    return len(text) >= 3 and text[1] == ":" and text[2] in "/\\" and text[0].isalpha()


def expand(path: str | os.PathLike[str] | None) -> Path | None:
    """Expand ``~`` and both ``$VAR`` / ``%VAR%`` styles.

    Windows-absolute paths are dropped on non-Windows hosts.  The shipped
    config.yaml lists both Windows and POSIX search roots so one file works
    everywhere; without this filter ``C:/MMD`` would be treated as a *relative*
    path on Linux and silently resolve to ``$CWD/C:/MMD``, which then shows up in
    the sandbox's allow-list as a real directory. Returning ``None`` lets
    :func:`_expand_all` skip it.
    """
    if path is None:
        return None
    text = str(path)
    if not text:
        return None
    # Windows-style %VAR%
    if "%" in text:
        for key, value in os.environ.items():
            text = text.replace(f"%{key}%", value)
    text = os.path.expandvars(text)

    if os.name != "nt" and _is_windows_absolute(text):
        return None

    return Path(text).expanduser()


def _expand_all(paths: Iterable[str] | None) -> list[Path]:
    return [p for p in (expand(x) for x in (paths or [])) if p is not None]


@dataclass(slots=True)
class MMDSection:
    exe_path: Path | None = None
    search_roots: list[Path] = field(default_factory=list)
    startup_timeout_sec: int = 30
    single_instance: bool = True


@dataclass(slots=True)
class WorkspaceSection:
    root: Path = field(default_factory=lambda: Path.home() / "mmd-mcp-workspace")
    extra_write_dirs: list[Path] = field(default_factory=list)
    read_only_dirs: list[Path] = field(default_factory=list)
    allowed_write_extensions: list[str] = field(
        default_factory=lambda: [
            ".vmd", ".pmm", ".pmx", ".png", ".jpg", ".avi", ".mp4",
            ".wav", ".json", ".yaml", ".log", ".db", ".txt",
        ]
    )
    max_write_size_mb: int = 2048


@dataclass(slots=True)
class ApprovalSection:
    enabled: bool = True
    require_for: list[str] = field(
        default_factory=lambda: [
            "file_write", "project_update", "render", "process_launch", "pose_fix",
        ]
    )
    token_ttl_sec: int = 900


@dataclass(slots=True)
class AssetsSection:
    library_roots: list[Path] = field(default_factory=list)
    index_db: Path | None = None
    thumbnail_dir: Path | None = None
    user_instruction_priority: bool = True


@dataclass(slots=True)
class RenderSection:
    ffmpeg_path: Path | None = None
    output_dir: Path | None = None
    container: str = "mp4"
    video_codec: str = "libx264"
    crf: int = 18
    preset: str = "slow"
    audio_codec: str = "aac"
    audio_bitrate: str = "320k"
    fps: int = 60
    keep_intermediate_avi: bool = False


@dataclass(slots=True)
class MotionSection:
    fps: int = 30
    default_easing: str = "ease_in_out"
    smoothing_window: int = 3
    key_reduction_tolerance_deg: float = 0.35
    key_reduction_tolerance_pos: float = 0.01


@dataclass(slots=True)
class VisionSection:
    enabled: bool = True
    backend: str = "mediapipe"
    screenshot_dir: Path | None = None
    max_feedback_iterations: int = 3


@dataclass(slots=True)
class LoggingSection:
    level: str = "INFO"
    file: Path | None = None
    progress_notifications: bool = True


@dataclass(slots=True)
class PluginsSection:
    enabled: bool = True
    search_paths: list[Path] = field(default_factory=list)


@dataclass(slots=True)
class Config:
    """Fully resolved server configuration."""

    mmd: MMDSection = field(default_factory=MMDSection)
    workspace: WorkspaceSection = field(default_factory=WorkspaceSection)
    approval: ApprovalSection = field(default_factory=ApprovalSection)
    assets: AssetsSection = field(default_factory=AssetsSection)
    render: RenderSection = field(default_factory=RenderSection)
    motion: MotionSection = field(default_factory=MotionSection)
    vision: VisionSection = field(default_factory=VisionSection)
    logging: LoggingSection = field(default_factory=LoggingSection)
    plugins: PluginsSection = field(default_factory=PluginsSection)
    source_path: Path | None = None

    # ---------------------------------------------------------------- factory
    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None, source: Path | None = None) -> "Config":
        raw = raw or {}
        mmd_raw = raw.get("mmd") or {}
        ws_raw = raw.get("workspace") or {}
        ap_raw = raw.get("approval") or {}
        as_raw = raw.get("assets") or {}
        rn_raw = raw.get("render") or {}
        mo_raw = raw.get("motion") or {}
        vi_raw = raw.get("vision") or {}
        lo_raw = raw.get("logging") or {}
        pl_raw = raw.get("plugins") or {}

        ws_root = expand(ws_raw.get("root")) or (Path.home() / "mmd-mcp-workspace")

        cfg = cls(
            mmd=MMDSection(
                exe_path=expand(mmd_raw.get("exe_path")),
                search_roots=_expand_all(mmd_raw.get("search_roots")),
                startup_timeout_sec=int(mmd_raw.get("startup_timeout_sec", 30)),
                single_instance=bool(mmd_raw.get("single_instance", True)),
            ),
            workspace=WorkspaceSection(
                root=ws_root,
                extra_write_dirs=_expand_all(ws_raw.get("extra_write_dirs")),
                read_only_dirs=_expand_all(ws_raw.get("read_only_dirs")),
                allowed_write_extensions=[
                    e.lower() if e.startswith(".") else f".{e.lower()}"
                    for e in ws_raw.get(
                        "allowed_write_extensions",
                        WorkspaceSection().allowed_write_extensions,
                    )
                ],
                max_write_size_mb=int(ws_raw.get("max_write_size_mb", 2048)),
            ),
            approval=ApprovalSection(
                enabled=bool(ap_raw.get("enabled", True)),
                require_for=list(ap_raw.get("require_for", ApprovalSection().require_for)),
                token_ttl_sec=int(ap_raw.get("token_ttl_sec", 900)),
            ),
            assets=AssetsSection(
                library_roots=_expand_all(as_raw.get("library_roots")) or [ws_root / "assets"],
                index_db=expand(as_raw.get("index_db")) or ws_root / ".cache" / "assets.sqlite3",
                thumbnail_dir=expand(as_raw.get("thumbnail_dir")) or ws_root / ".cache" / "thumbnails",
                user_instruction_priority=bool(as_raw.get("user_instruction_priority", True)),
            ),
            render=RenderSection(
                ffmpeg_path=expand(rn_raw.get("ffmpeg_path")),
                output_dir=expand(rn_raw.get("output_dir")) or ws_root / "output",
                container=str(rn_raw.get("container", "mp4")),
                video_codec=str(rn_raw.get("video_codec", "libx264")),
                crf=int(rn_raw.get("crf", 18)),
                preset=str(rn_raw.get("preset", "slow")),
                audio_codec=str(rn_raw.get("audio_codec", "aac")),
                audio_bitrate=str(rn_raw.get("audio_bitrate", "320k")),
                fps=int(rn_raw.get("fps", 60)),
                keep_intermediate_avi=bool(rn_raw.get("keep_intermediate_avi", False)),
            ),
            motion=MotionSection(
                fps=int(mo_raw.get("fps", 30)),
                default_easing=str(mo_raw.get("default_easing", "ease_in_out")),
                smoothing_window=int(mo_raw.get("smoothing_window", 3)),
                key_reduction_tolerance_deg=float(mo_raw.get("key_reduction_tolerance_deg", 0.35)),
                key_reduction_tolerance_pos=float(mo_raw.get("key_reduction_tolerance_pos", 0.01)),
            ),
            vision=VisionSection(
                enabled=bool(vi_raw.get("enabled", True)),
                backend=str(vi_raw.get("backend", "mediapipe")),
                screenshot_dir=expand(vi_raw.get("screenshot_dir")) or ws_root / ".cache" / "screenshots",
                max_feedback_iterations=int(vi_raw.get("max_feedback_iterations", 3)),
            ),
            logging=LoggingSection(
                level=str(lo_raw.get("level", "INFO")).upper(),
                file=expand(lo_raw.get("file")) or ws_root / "logs" / "mmd-mcp.log",
                progress_notifications=bool(lo_raw.get("progress_notifications", True)),
            ),
            plugins=PluginsSection(
                enabled=bool(pl_raw.get("enabled", True)),
                search_paths=_expand_all(pl_raw.get("search_paths")) or [ws_root / "plugins"],
            ),
            source_path=source,
        )
        return cfg

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None) -> "Config":
        """Load config from *path*, ``$MMD_MCP_CONFIG`` or the first default name."""
        candidate = expand(path) or expand(os.environ.get("MMD_MCP_CONFIG"))
        if candidate is None:
            for name in DEFAULT_CONFIG_NAMES:
                probe = Path.cwd() / name
                if probe.exists():
                    candidate = probe
                    break
        if candidate is None or not candidate.exists():
            return cls.from_dict({}, source=None)

        text = candidate.read_text(encoding="utf-8")
        if candidate.suffix.lower() == ".json":
            import json

            raw = json.loads(text)
        else:
            if yaml is None:  # pragma: no cover
                raise RuntimeError("PyYAML is required to read YAML configuration")
            raw = yaml.safe_load(text) or {}
        return cls.from_dict(raw, source=candidate)

    # ------------------------------------------------------------- utilities
    def ensure_directories(self) -> None:
        """Create the workspace tree. Called by ``mmd-mcp setup`` and at boot."""
        targets = [
            self.workspace.root,
            self.workspace.root / "assets",
            self.workspace.root / "projects",
            self.workspace.root / "motions",
            self.render.output_dir,
            self.logging.file.parent if self.logging.file else None,
            self.assets.index_db.parent if self.assets.index_db else None,
            self.assets.thumbnail_dir,
            self.vision.screenshot_dir,
            *self.plugins.search_paths,
        ]
        for target in targets:
            if target is not None:
                target.mkdir(parents=True, exist_ok=True)


_CACHED: Config | None = None


def get_config(reload: bool = False, path: str | os.PathLike[str] | None = None) -> Config:
    """Process-wide config singleton (explicit ``reload=True`` to refresh)."""
    global _CACHED
    if _CACHED is None or reload or path is not None:
        _CACHED = Config.load(path)
    return _CACHED


def set_config(config: Config) -> None:
    """Inject a config (used heavily by tests)."""
    global _CACHED
    _CACHED = config
