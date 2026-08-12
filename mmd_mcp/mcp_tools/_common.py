"""Shared plumbing for the MCP tool layer.

Every tool in this package returns a **plain JSON-serialisable dict**, never a
raised exception for expected conditions.  An LLM cannot catch a Python
traceback; it can read ``{"ok": false, "error": ..., "hint": ...}`` and act on
it.  That is the single most important convention in this layer.

Three shapes come back:

* ``{"ok": true, ...}``                       -- success
* ``{"ok": false, "error": ..., "hint": ...}`` -- failure the LLM can fix
* ``{"status": "approval_required", ...}``     -- needs the user, not the LLM

The last one is the spec's safety requirement made concrete: a critical tool
returns a token, the client shows the user the summary, and the LLM re-calls the
same tool with ``approval_token=`` once the human says yes.
"""

from __future__ import annotations

import functools
import importlib
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..config import Config, get_config
from ..security import ApprovalRequired, SecurityError, get_approval_manager

__all__ = [
    "ToolError",
    "ok",
    "fail",
    "tool_result",
    "progress",
    "set_progress_sink",
    "clear_progress_sink",
    "resolve_input_path",
    "resolve_output_path",
    "as_int_list",
    "as_vec3",
    "run_plugin_filter",
]


class ToolError(Exception):
    """An expected, user-correctable failure.  Carries a fix suggestion."""

    def __init__(self, message: str, *, hint: str = "", **details: Any) -> None:
        super().__init__(message)
        self.hint = hint
        self.details = details


# ---------------------------------------------------------------------------
# Environment / setup failures
# ---------------------------------------------------------------------------
#
# "FFmpeg isn't installed" and "MMD isn't running" are not bugs -- they are the
# two most common states a fresh install is in.  Reported as category="internal"
# with "This looks like a bug, report it with the traceback", an LLM will either
# file a bug against us or keep retrying the same call, when the actual fix is
# one install step the *user* has to perform.  They get their own category so
# the model can tell the human what to do and move on.

_SETUP_HINTS: dict[str, str] = {
    "FFmpegError": (
        "FFmpeg is required for video encoding. Ask the user to install it "
        "(https://ffmpeg.org/download.html) and either put it on PATH or set "
        "render.ffmpeg_path in config.yaml, then restart the server. Everything else "
        "-- motion, camera, lighting, .vmd output -- works without it."
    ),
    "Win32Unavailable": (
        "This tool drives the MMD window, so it needs Windows plus pywin32 "
        "(pip install 'mmd-mcp-server[win32]'). Every file-based tool still works: "
        "generate the .vmd here and tell the user to load it in MMD manually."
    ),
    "MMDNotRunningError": (
        "MMD is not running. Call mmd_status() to confirm, then launch_mmd() -- which "
        "asks the user for permission first -- before retrying this call."
    ),
    "MMDNotFoundError": (
        "MikuMikuDance.exe could not be located. Call find_mmd_installation() to search "
        "the usual places, or ask the user to set mmd.exe_path in config.yaml and "
        "restart the server."
    ),
}

_GENERIC_SETUP_HINT = (
    "This is an environment/setup problem rather than a bad argument. Tell the user "
    "what is missing; retrying the same call will not help until they fix it."
)


@functools.lru_cache(maxsize=1)
def _setup_error_types() -> tuple[type[BaseException], ...]:
    """Resolve the environment-failure exception classes, lazily and defensively.

    Imported on first use rather than at module scope on purpose.  ``core.render``
    and ``win32_gui`` pull in the ffmpeg/GUI/vision stack, and this module sits
    underneath *every* tool -- including the parser-only ones that must stay cheap
    to import and usable with no optional dependencies installed.  Anything that
    fails to import is simply skipped, so a missing extra degrades the classifier
    instead of breaking the whole tool layer.
    """

    found: list[type[BaseException]] = []
    for module_name, attr in (
        ("mmd_mcp.core.render", "FFmpegError"),
        ("mmd_mcp.win32_gui.win32_api", "Win32Unavailable"),
        ("mmd_mcp.win32_gui.process_control", "MMDNotRunningError"),
        ("mmd_mcp.win32_gui.process_control", "MMDNotFoundError"),
    ):
        try:
            module = importlib.import_module(module_name)
        except Exception:  # noqa: BLE001 - an optional dep must never break classification
            continue
        exc_type = getattr(module, attr, None)
        if isinstance(exc_type, type) and issubclass(exc_type, BaseException):
            found.append(exc_type)
    return tuple(found)


# ---------------------------------------------------------------------------
# Result envelopes
# ---------------------------------------------------------------------------


def ok(**payload: Any) -> dict:
    result: dict[str, Any] = {"ok": True}
    result.update(payload)
    return result


def fail(error: str, *, hint: str = "", **payload: Any) -> dict:
    result: dict[str, Any] = {"ok": False, "error": error}
    if hint:
        result["hint"] = hint
    result.update(payload)
    return result


def tool_result(func: Callable[..., Any]) -> Callable[..., dict]:
    """Decorator: convert exceptions into structured tool results.

    Ordering matters here.  ``ApprovalRequired`` must be caught *before* the
    generic handler so it surfaces as an approval prompt rather than an error --
    it is a normal part of the protocol, not a failure.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> dict:
        try:
            result = func(*args, **kwargs)
        except ApprovalRequired as exc:
            return exc.request.to_payload()
        except ToolError as exc:
            return fail(str(exc), hint=exc.hint, **exc.details)
        except SecurityError as exc:
            return fail(
                str(exc),
                hint=(
                    "The path is outside the workspace. Either move the file into the "
                    "workspace or add its folder to workspace.extra_write_dirs in config.yaml, "
                    "then ask the user to restart the server."
                ),
                category="security",
            )
        except _setup_error_types() as exc:
            # Before FileNotFoundError on purpose: MMDNotFoundError subclasses it,
            # and the generic not_found hint ("call search_assets()") is actively
            # misleading for a missing MikuMikuDance.exe -- the asset index only
            # ever contains models and motions, never the executable.
            return fail(
                f"{type(exc).__name__}: {exc}",
                hint=_SETUP_HINTS.get(type(exc).__name__, _GENERIC_SETUP_HINT),
                category="setup",
            )
        except FileNotFoundError as exc:
            return fail(
                f"file not found: {exc}",
                hint="Call list_assets() or search_assets() to find the correct path.",
                category="not_found",
            )
        except KeyError as exc:
            # KeyError from our own preset lookups already contains the option list.
            return fail(str(exc).strip("'\""), hint="Use one of the listed values.", category="bad_argument")
        except (ValueError, TypeError) as exc:
            return fail(str(exc), hint="Check argument types and ranges.", category="bad_argument")
        except NotImplementedError as exc:
            return fail(
                str(exc) or "not available on this platform",
                hint="This tool requires Windows with MMD installed.",
                category="unsupported",
            )
        except Exception as exc:  # noqa: BLE001 - the server must never die on one tool
            return fail(
                f"{type(exc).__name__}: {exc}",
                hint="This looks like a bug. Report it with the traceback below.",
                category="internal",
                traceback=traceback.format_exc(limit=8),
            )

        if isinstance(result, dict):
            # An approval prompt is its own envelope and must never be stamped
            # with ok=true.  Some core helpers (render_pipeline) catch
            # ApprovalRequired themselves and *return* the payload rather than
            # letting it propagate, so without this guard the same protocol event
            # comes back as {"status": "approval_required", "ok": true} from one
            # tool and without "ok" from another -- and an LLM reading ok=true
            # would reasonably conclude the render already happened.
            if result.get("status") == "approval_required":
                return result
            result.setdefault("ok", True)
            return result
        return ok(result=result)

    return wrapper


# ---------------------------------------------------------------------------
# Progress notifications (spec 5: real-time MCP progress)
# ---------------------------------------------------------------------------
#
# The sink is injected by main.py so that long operations can report through the
# live MCP session, and left unset in tests / library use.  Core modules take a
# ``progress_callback``; this is the bridge for the tool layer.

_PROGRESS_SINK: Callable[[str, float, str], None] | None = None


def set_progress_sink(sink: Callable[[str, float, str], None]) -> None:
    global _PROGRESS_SINK
    _PROGRESS_SINK = sink


def clear_progress_sink() -> None:
    global _PROGRESS_SINK
    _PROGRESS_SINK = None


def progress(stage: str, fraction: float, message: str = "") -> None:
    """Report progress, e.g. ``progress("VMD計算中", 0.4)``.

    Never raises: a broken notification channel must not abort a two-hour render.
    """

    fraction = max(0.0, min(1.0, float(fraction)))
    if _PROGRESS_SINK is not None:
        try:
            _PROGRESS_SINK(stage, fraction, message)
        except Exception:  # noqa: BLE001
            pass
    try:
        from ..plugins import get_registry

        get_registry().run_hooks("on_progress", stage, fraction, message)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Argument coercion
# ---------------------------------------------------------------------------


def resolve_input_path(
    reference: str,
    *,
    kind: str | None = None,
    config: Config | None = None,
) -> Path:
    """Turn a user reference into a concrete readable path.

    Honours the spec's asset-instruction-first rule: if the reference is already
    a real path we use it verbatim and never second-guess it with a search.
    """

    from ..asset_manager.catalog import resolve_asset
    from ..security import ensure_readable

    cfg = config or get_config()
    direct = Path(reference).expanduser()
    if direct.exists():
        return ensure_readable(direct, cfg)

    result = resolve_asset(reference, kind=kind, config=cfg)
    if result.resolved:
        return ensure_readable(Path(result.resolved), cfg)

    if result.needs_user_choice:
        raise ToolError(
            f"{len(result.candidates)} assets match {reference!r} -- ask the user which one",
            hint="Present the candidates to the user and re-call with the exact path.",
            candidates=[c.to_dict() for c in result.candidates],
            needs_user_choice=True,
        )
    raise ToolError(
        f"could not resolve asset {reference!r}",
        hint=(
            "Run build_asset_index() first if the library has not been indexed, "
            "or pass a full file path."
        ),
    )


def resolve_output_path(
    path: str,
    *,
    default_subdir: str = "output",
    default_suffix: str = "",
    config: Config | None = None,
) -> Path:
    """Resolve a write target inside the workspace, validating it."""

    from ..security import ensure_writable

    cfg = config or get_config()
    target = Path(path).expanduser()
    if not target.is_absolute():
        root = Path(cfg.workspace.root).expanduser()
        target = root / default_subdir / target
    if default_suffix and not target.suffix:
        target = target.with_suffix(default_suffix)
    return ensure_writable(target, cfg)


def as_int_list(value: Any) -> list[int]:
    """Accept ``[1,2]``, ``"1,2"``, ``"1 2"`` or ``3`` -- LLMs produce all of these."""

    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [int(value)]
    if isinstance(value, str):
        parts = [p for p in value.replace(",", " ").split() if p]
        return [int(float(p)) for p in parts]
    if isinstance(value, Iterable):
        return [int(float(v)) for v in value]
    raise ToolError(f"cannot interpret {value!r} as a list of integers")


def as_vec3(value: Any, *, default: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    """Accept ``[x,y,z]``, ``"x,y,z"``, ``{"x":..}`` or None."""

    if value is None:
        return (float(default[0]), float(default[1]), float(default[2]))
    if isinstance(value, dict):
        return (float(value.get("x", 0.0)), float(value.get("y", 0.0)), float(value.get("z", 0.0)))
    if isinstance(value, str):
        parts = [p for p in value.replace(",", " ").split() if p]
        if len(parts) != 3:
            raise ToolError(f"expected 3 numbers, got {value!r}")
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    seq = list(value)
    if len(seq) != 3:
        raise ToolError(f"expected 3 numbers, got {value!r}")
    return (float(seq[0]), float(seq[1]), float(seq[2]))


def run_plugin_filter(point: str, value: Any, *args: Any, **kwargs: Any) -> Any:
    """Pass a value through plugin hooks, tolerating a missing registry."""

    try:
        from ..plugins import get_registry

        return get_registry().filter_through_hooks(point, value, *args, **kwargs)
    except Exception:  # noqa: BLE001
        return value


def approval_manager():
    return get_approval_manager()
