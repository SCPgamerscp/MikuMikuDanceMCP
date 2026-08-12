"""Locate, launch, monitor and stop MikuMikuDance.exe.

Auto-Discovery order (first hit wins):
  1. ``config.mmd.exe_path``
  2. an already-running MikuMikuDance process
  3. the Windows uninstall registry
  4. a bounded scan of ``config.mmd.search_roots``

The scan is depth-limited on purpose: an unbounded walk of C:\\ takes minutes
and is a terrible first-run experience.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config, get_config
from ..security import ApprovalRequired, get_approval_manager

MMD_EXE_NAMES = ("MikuMikuDance.exe", "MMD.exe", "MikuMikuDanceE.exe")
MMD_WINDOW_TITLE_HINTS = ("MikuMikuDance", "MMD")


class MMDNotFoundError(FileNotFoundError):
    """Raised when MikuMikuDance.exe cannot be located."""


class MMDNotRunningError(RuntimeError):
    """Raised when an operation needs a live MMD process and there isn't one."""


@dataclass(slots=True)
class MMDProcessInfo:
    """Snapshot of the MMD process/window state."""

    running: bool = False
    pid: int | None = None
    exe_path: str | None = None
    window_handle: int | None = None
    window_title: str | None = None
    window_rect: tuple[int, int, int, int] | None = None
    responding: bool = True
    memory_mb: float | None = None
    started_at: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "running": self.running,
            "pid": self.pid,
            "exe_path": self.exe_path,
            "window_handle": self.window_handle,
            "window_title": self.window_title,
            "window_rect": list(self.window_rect) if self.window_rect else None,
            "responding": self.responding,
            "memory_mb": round(self.memory_mb, 1) if self.memory_mb else None,
            "uptime_sec": round(time.time() - self.started_at, 1) if self.started_at else None,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def _from_registry() -> list[Path]:
    if sys.platform != "win32":
        return []
    found: list[Path] = []
    try:
        import winreg  # type: ignore[import-not-found]

        roots = [
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        ]
        for hive, subkey in roots:
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    for i in range(winreg.QueryInfoKey(key)[0]):
                        try:
                            name = winreg.EnumKey(key, i)
                            with winreg.OpenKey(key, name) as entry:
                                display, _ = winreg.QueryValueEx(entry, "DisplayName")
                                if "mikumikudance" not in str(display).lower():
                                    continue
                                location, _ = winreg.QueryValueEx(entry, "InstallLocation")
                                for exe in MMD_EXE_NAMES:
                                    candidate = Path(location) / exe
                                    if candidate.exists():
                                        found.append(candidate)
                        except (OSError, FileNotFoundError):
                            continue
            except OSError:
                continue
    except ImportError:  # pragma: no cover
        pass
    return found


def _from_running_process() -> list[Path]:
    if sys.platform != "win32":
        return []
    try:
        import psutil  # type: ignore[import-not-found]

        out = []
        for proc in psutil.process_iter(["name", "exe"]):
            if proc.info.get("name") in MMD_EXE_NAMES and proc.info.get("exe"):
                out.append(Path(proc.info["exe"]))
        return out
    except ImportError:
        pass

    # psutil-free fallback via WMIC/tasklist.
    try:
        result = subprocess.run(
            ["wmic", "process", "where", "name='MikuMikuDance.exe'", "get", "ExecutablePath"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        return [
            Path(line.strip())
            for line in result.stdout.splitlines()
            if line.strip() and line.strip().lower().endswith(".exe")
        ]
    except (OSError, subprocess.SubprocessError):
        return []


def _scan_roots(roots: list[Path], max_depth: int = 4) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            depth = len(Path(dirpath).parts) - base_depth
            if depth >= max_depth:
                dirnames[:] = []
                continue
            # Skip noisy directories that never contain MMD.
            dirnames[:] = [
                d for d in dirnames
                if not d.startswith((".", "$")) and d.lower() not in {"node_modules", "windows"}
            ]
            for exe in MMD_EXE_NAMES:
                if exe in filenames:
                    found.append(Path(dirpath) / exe)
    return found


def discover_mmd(config: Config | None = None) -> list[Path]:
    """Return every MikuMikuDance.exe we can find, best candidate first."""
    cfg = config or get_config()
    candidates: list[Path] = []

    if cfg.mmd.exe_path and Path(cfg.mmd.exe_path).exists():
        candidates.append(Path(cfg.mmd.exe_path))
    candidates.extend(_from_running_process())
    candidates.extend(_from_registry())
    candidates.extend(_scan_roots(cfg.mmd.search_roots))

    seen: set[str] = set()
    unique: list[Path] = []
    for c in candidates:
        key = str(c).lower()
        if key not in seen and c.exists():
            seen.add(key)
            unique.append(c)
    return unique


def resolve_mmd_path(config: Config | None = None) -> Path:
    """The single best MMD executable, or raise with actionable advice."""
    found = discover_mmd(config)
    if found:
        return found[0]
    cfg = config or get_config()
    raise MMDNotFoundError(
        "MikuMikuDance.exe was not found. Searched: config value "
        f"({cfg.mmd.exe_path}), running processes, the uninstall registry, and "
        f"{len(cfg.mmd.search_roots)} configured root(s). "
        "Fix by setting `mmd.exe_path` in config.yaml or running `mmd-mcp setup`."
    )


# ---------------------------------------------------------------------------
# Status / launch / stop
# ---------------------------------------------------------------------------

def get_status(config: Config | None = None) -> MMDProcessInfo:
    """Inspect the current MMD process and its main window."""
    info = MMDProcessInfo()

    if sys.platform != "win32":
        info.notes.append(
            "Not running on Windows: MMD process control is unavailable. "
            "File-based tools (VMD/PMX/PMM) still work fully."
        )
        return info

    try:
        import psutil  # type: ignore[import-not-found]

        for proc in psutil.process_iter(["pid", "name", "exe", "create_time"]):
            if proc.info.get("name") in MMD_EXE_NAMES:
                info.running = True
                info.pid = proc.info["pid"]
                info.exe_path = proc.info.get("exe")
                info.started_at = proc.info.get("create_time")
                try:
                    info.memory_mb = proc.memory_info().rss / 1048576.0
                except Exception:  # pragma: no cover - permission edge cases
                    pass
                break
    except ImportError:
        info.notes.append("psutil is not installed; process metrics are unavailable.")

    from .win32_api import find_mmd_window

    window = find_mmd_window()
    if window is not None:
        info.window_handle = window.handle
        info.window_title = window.title
        info.window_rect = window.rect
        info.responding = window.responding
        info.running = True

    return info


def launch_mmd(
    config: Config | None = None,
    *,
    approval_token: str | None = None,
    wait_for_window: bool = True,
) -> MMDProcessInfo:
    """Start MikuMikuDance (guarded by the ``process_launch`` approval gate)."""
    cfg = config or get_config()
    exe = resolve_mmd_path(cfg)

    existing = get_status(cfg)
    if existing.running and cfg.mmd.single_instance:
        existing.notes.append(
            "MikuMikuDance is already running; reusing the existing instance "
            "(mmd.single_instance is true)."
        )
        return existing

    get_approval_manager().guard(
        "process_launch",
        f"Launch MikuMikuDance from {exe}",
        approval_token,
        exe_path=str(exe),
    )

    if sys.platform != "win32":
        raise RuntimeError("Launching MMD requires Windows.")

    subprocess.Popen([str(exe)], cwd=str(exe.parent), close_fds=True)

    if wait_for_window:
        deadline = time.time() + cfg.mmd.startup_timeout_sec
        while time.time() < deadline:
            status = get_status(cfg)
            if status.window_handle is not None:
                status.notes.append(f"MMD started from {exe}")
                return status
            time.sleep(0.5)
        raise TimeoutError(
            f"MMD was launched but no window appeared within "
            f"{cfg.mmd.startup_timeout_sec}s. It may be showing a splash/error dialog."
        )

    return get_status(cfg)


def stop_mmd(
    config: Config | None = None,
    *,
    approval_token: str | None = None,
    force: bool = False,
) -> dict:
    """Close MMD. Never forces by default -- unsaved project work is sacred."""
    cfg = config or get_config()
    status = get_status(cfg)
    if not status.running:
        return {"stopped": False, "reason": "MikuMikuDance is not running."}

    get_approval_manager().guard(
        "process_launch",
        f"Close MikuMikuDance (pid {status.pid}). "
        f"{'FORCE KILL - unsaved changes will be lost!' if force else 'A graceful close request will be sent; MMD may prompt to save.'}",
        approval_token,
        pid=status.pid,
        force=force,
    )

    if sys.platform != "win32":
        raise RuntimeError("Stopping MMD requires Windows.")

    if not force and status.window_handle is not None:
        from .win32_api import close_window

        close_window(status.window_handle)
        return {"stopped": True, "method": "graceful", "pid": status.pid}

    try:
        import psutil  # type: ignore[import-not-found]

        proc = psutil.Process(status.pid)
        proc.kill()
        return {"stopped": True, "method": "kill", "pid": status.pid}
    except ImportError:
        subprocess.run(["taskkill", "/PID", str(status.pid), "/F"], check=False)
        return {"stopped": True, "method": "taskkill", "pid": status.pid}


def ensure_running(config: Config | None = None, *, approval_token: str | None = None) -> MMDProcessInfo:
    """Return a live MMD, launching it if needed."""
    status = get_status(config)
    if status.running and status.window_handle is not None:
        return status
    return launch_mmd(config, approval_token=approval_token)


def watchdog_check(
    config: Config | None = None,
    *,
    memory_limit_mb: float = 4096.0,
) -> dict:
    """Health probe: is MMD alive, responding, and not leaking memory?"""
    status = get_status(config)
    problems: list[str] = []

    if not status.running:
        problems.append("MikuMikuDance is not running.")
    if status.running and not status.responding:
        problems.append("The MMD window is not responding (it may be busy rendering).")
    if status.memory_mb and status.memory_mb > memory_limit_mb:
        problems.append(
            f"MMD is using {status.memory_mb:.0f} MB (over the {memory_limit_mb:.0f} MB "
            "limit); a restart is recommended before long renders."
        )

    return {
        "healthy": not problems,
        "problems": problems,
        "status": status.to_dict(),
        "recommended_action": (
            "restart" if any("not responding" in p or "MB" in p for p in problems)
            else ("launch" if not status.running else "none")
        ),
    }


def find_ffmpeg(config: Config | None = None) -> Path | None:
    """Locate FFmpeg for the render pipeline."""
    cfg = config or get_config()
    if cfg.render.ffmpeg_path and Path(cfg.render.ffmpeg_path).exists():
        return Path(cfg.render.ffmpeg_path)
    which = shutil.which("ffmpeg")
    return Path(which) if which else None
