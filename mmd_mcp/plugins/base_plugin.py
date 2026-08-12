"""Plugin base class and registry.

Spec section 6: different AI agents and humans must be able to add capability
without editing the core.  A plugin is therefore the *only* sanctioned way to
extend the tool surface from outside the package, and it gets exactly two
extension points:

1. **Tools** -- new MCP tools, declared with :func:`tool`.
2. **Hooks** -- interception points around existing behaviour, declared with
   :func:`hook`.

Plugins are discovered from ``plugins.search_paths`` in config.yaml and from the
``mmd_mcp.plugins`` entry-point group, so a plugin can ship as a loose .py file
during development and as a pip package later without changing its code.

Deliberate design constraint: a plugin never gets to bypass the sandbox or the
approval gate.  Plugin tools go through :mod:`mmd_mcp.security` like everything
else.  If a plugin wants to write a file it calls ``safe_write_bytes``; there is
no escape hatch, on purpose.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from ..config import Config, get_config

__all__ = [
    "HOOK_POINTS",
    "PluginError",
    "PluginTool",
    "PluginHook",
    "MMDPlugin",
    "PluginRegistry",
    "tool",
    "hook",
    "get_registry",
    "load_plugins",
    "reset_registry",
]


# Hook points are a closed set on purpose: an open-ended "hook anything" API
# would make the core impossible to refactor without breaking third parties.
HOOK_POINTS: dict[str, str] = {
    "before_motion_save": "(motion, path) -> motion | None. Last chance to alter a VMD.",
    "after_motion_load": "(motion, path) -> motion | None. Normalise incoming VMDs.",
    "before_render": "(request) -> request | None. Adjust encode settings.",
    "after_render": "(result) -> None. Notify, upload, log.",
    "before_approval": "(request) -> None. Audit or annotate approval prompts.",
    "on_pose_built": "(motion, context) -> motion | None. Post-process generated poses.",
    "on_vision_feedback": "(evaluation) -> dict | None. Add custom quality metrics.",
    "on_progress": "(stage, fraction, message) -> None. Mirror progress elsewhere.",
    "on_startup": "(config) -> None. Warm caches, validate external deps.",
    "on_shutdown": "() -> None. Flush, close handles.",
}


class PluginError(RuntimeError):
    """A plugin failed to load or misdeclared itself."""


# ---------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PluginTool:
    name: str
    func: Callable[..., Any]
    description: str = ""
    plugin: str = ""

    def signature(self) -> str:
        try:
            return f"{self.name}{inspect.signature(self.func)}"
        except (TypeError, ValueError):
            return self.name

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "plugin": self.plugin,
            "signature": self.signature(),
        }


@dataclass(slots=True)
class PluginHook:
    point: str
    func: Callable[..., Any]
    priority: int = 100
    plugin: str = ""

    def to_dict(self) -> dict:
        return {
            "point": self.point,
            "priority": self.priority,
            "plugin": self.plugin,
            "function": getattr(self.func, "__name__", repr(self.func)),
        }


def tool(name: str | None = None, *, description: str = "") -> Callable[[Callable], Callable]:
    """Mark a plugin method as an MCP tool.

    ::

        class MyPlugin(MMDPlugin):
            name = "my_plugin"

            @tool(description="Return the answer")
            def answer(self) -> int:
                return 42
    """

    def decorator(func: Callable) -> Callable:
        func.__mmd_tool__ = {  # type: ignore[attr-defined]
            "name": name or func.__name__,
            "description": description or (func.__doc__ or "").strip().split("\n")[0],
        }
        return func

    return decorator


def hook(point: str, *, priority: int = 100) -> Callable[[Callable], Callable]:
    """Mark a plugin method as a hook implementation for ``point``."""

    if point not in HOOK_POINTS:
        raise PluginError(
            f"unknown hook point {point!r}; valid points: {', '.join(sorted(HOOK_POINTS))}"
        )

    def decorator(func: Callable) -> Callable:
        func.__mmd_hook__ = {"point": point, "priority": priority}  # type: ignore[attr-defined]
        return func

    return decorator


# ---------------------------------------------------------------------------
# Plugin base
# ---------------------------------------------------------------------------


class MMDPlugin:
    """Subclass this and set ``name``.

    Override :meth:`setup` for anything that needs the config, rather than doing
    work in ``__init__`` -- that keeps plugin construction cheap enough to
    enumerate plugins without side effects.
    """

    name: str = ""
    version: str = "0.1.0"
    description: str = ""
    author: str = ""
    requires: tuple[str, ...] = ()

    def __init__(self, config: Config | None = None) -> None:
        if not self.name:
            raise PluginError(f"{type(self).__name__} must define a non-empty `name`")
        self.config = config or get_config()
        self._enabled = True
        self.disabled_reason = ""

    # -- lifecycle ---------------------------------------------------------
    def setup(self) -> None:
        """Called once after loading.  Raise to refuse activation."""

    def teardown(self) -> None:
        """Called on server shutdown."""

    @property
    def enabled(self) -> bool:
        return self._enabled

    def disable(self, reason: str = "") -> None:
        self._enabled = False
        self.disabled_reason = reason

    # -- introspection -----------------------------------------------------
    def tools(self) -> list[PluginTool]:
        found: list[PluginTool] = []
        for attr_name in dir(self):
            if attr_name.startswith("__"):
                continue
            attr = getattr(self, attr_name, None)
            meta = getattr(attr, "__mmd_tool__", None)
            if meta and callable(attr):
                found.append(
                    PluginTool(
                        name=meta["name"],
                        func=attr,
                        description=meta.get("description", ""),
                        plugin=self.name,
                    )
                )
        return found

    def hooks(self) -> list[PluginHook]:
        found: list[PluginHook] = []
        for attr_name in dir(self):
            if attr_name.startswith("__"):
                continue
            attr = getattr(self, attr_name, None)
            meta = getattr(attr, "__mmd_hook__", None)
            if meta and callable(attr):
                found.append(
                    PluginHook(
                        point=meta["point"],
                        func=attr,
                        priority=meta.get("priority", 100),
                        plugin=self.name,
                    )
                )
        return found

    def check_requirements(self) -> list[str]:
        """Return the list of missing importable modules from ``requires``."""

        missing = []
        for mod in self.requires:
            try:
                if importlib.util.find_spec(mod) is None:
                    missing.append(mod)
            except (ImportError, ValueError):
                missing.append(mod)
        return missing

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "enabled": self._enabled,
            "disabled_reason": self.disabled_reason,
            "tools": [t.name for t in self.tools()],
            "hooks": [h.point for h in self.hooks()],
            "missing_requirements": self.check_requirements(),
        }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass
class PluginRegistry:
    plugins: dict[str, MMDPlugin] = field(default_factory=dict)
    load_errors: list[dict] = field(default_factory=list)

    # -- registration ------------------------------------------------------
    def register(self, plugin: MMDPlugin, *, replace: bool = False) -> None:
        if plugin.name in self.plugins and not replace:
            raise PluginError(f"plugin {plugin.name!r} is already registered")

        # Tool name collisions are a hard error: silently shadowing another
        # plugin's tool would be an extremely confusing failure for the LLM.
        existing = {t.name: t.plugin for t in self.all_tools()}
        for t in plugin.tools():
            if t.name in existing and existing[t.name] != plugin.name:
                raise PluginError(
                    f"plugin {plugin.name!r} declares tool {t.name!r} which is already "
                    f"provided by {existing[t.name]!r}"
                )

        missing = plugin.check_requirements()
        if missing:
            plugin.disable(f"missing requirements: {', '.join(missing)}")
            self.load_errors.append(
                {
                    "plugin": plugin.name,
                    "error": f"missing requirements: {', '.join(missing)}",
                    "fatal": False,
                }
            )
        else:
            try:
                plugin.setup()
            except Exception as exc:  # noqa: BLE001 - one bad plugin must not kill the server
                plugin.disable(f"setup failed: {exc}")
                self.load_errors.append(
                    {
                        "plugin": plugin.name,
                        "error": f"setup failed: {exc}",
                        "traceback": traceback.format_exc(limit=5),
                        "fatal": False,
                    }
                )

        self.plugins[plugin.name] = plugin

    def unregister(self, name: str) -> None:
        plugin = self.plugins.pop(name, None)
        if plugin is not None:
            try:
                plugin.teardown()
            except Exception:  # noqa: BLE001
                pass

    # -- lookup ------------------------------------------------------------
    def all_tools(self) -> list[PluginTool]:
        out: list[PluginTool] = []
        for plugin in self.plugins.values():
            if plugin.enabled:
                out.extend(plugin.tools())
        return out

    def tool(self, name: str) -> PluginTool | None:
        for t in self.all_tools():
            if t.name == name:
                return t
        return None

    def hooks_for(self, point: str) -> list[PluginHook]:
        if point not in HOOK_POINTS:
            raise PluginError(f"unknown hook point {point!r}")
        found = [
            h
            for plugin in self.plugins.values()
            if plugin.enabled
            for h in plugin.hooks()
            if h.point == point
        ]
        return sorted(found, key=lambda h: h.priority)

    # -- dispatch ----------------------------------------------------------
    def run_hooks(self, point: str, *args: Any, **kwargs: Any) -> list[Any]:
        """Call every hook at ``point``, collecting non-None results.

        A raising hook is recorded and skipped.  A plugin bug must never take
        down a render that is otherwise fine.
        """

        results: list[Any] = []
        for h in self.hooks_for(point):
            try:
                value = h.func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                self.load_errors.append(
                    {
                        "plugin": h.plugin,
                        "error": f"hook {point} raised: {exc}",
                        "traceback": traceback.format_exc(limit=5),
                        "fatal": False,
                    }
                )
                continue
            if value is not None:
                results.append(value)
        return results

    def filter_through_hooks(self, point: str, value: Any, *args: Any, **kwargs: Any) -> Any:
        """Chain ``value`` through hooks, each optionally replacing it."""

        for h in self.hooks_for(point):
            try:
                new = h.func(value, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                self.load_errors.append(
                    {"plugin": h.plugin, "error": f"hook {point} raised: {exc}", "fatal": False}
                )
                continue
            if new is not None:
                value = new
        return value

    def shutdown(self) -> None:
        self.run_hooks("on_shutdown")
        for name in list(self.plugins):
            self.unregister(name)

    def summary(self) -> dict:
        return {
            "plugin_count": len(self.plugins),
            "enabled": [p.name for p in self.plugins.values() if p.enabled],
            "disabled": [p.name for p in self.plugins.values() if not p.enabled],
            "tools": [t.to_dict() for t in self.all_tools()],
            "hook_points": dict(sorted(HOOK_POINTS.items())),
            "load_errors": list(self.load_errors),
            "plugins": [p.to_dict() for p in self.plugins.values()],
        }


_REGISTRY: PluginRegistry | None = None


def get_registry() -> PluginRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = PluginRegistry()
    return _REGISTRY


def reset_registry() -> PluginRegistry:
    """Test helper: drop every registered plugin."""

    global _REGISTRY
    if _REGISTRY is not None:
        for name in list(_REGISTRY.plugins):
            _REGISTRY.unregister(name)
    _REGISTRY = PluginRegistry()
    return _REGISTRY


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _load_module_from_path(path: Path) -> Any:
    mod_name = f"mmd_mcp_plugin_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise PluginError(f"cannot load plugin module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _plugin_classes(module: Any) -> Iterable[type[MMDPlugin]]:
    for obj in vars(module).values():
        if (
            inspect.isclass(obj)
            and issubclass(obj, MMDPlugin)
            and obj is not MMDPlugin
            and getattr(obj, "name", "")
        ):
            yield obj


def load_plugins(
    config: Config | None = None,
    *,
    registry: PluginRegistry | None = None,
    search_paths: Iterable[str | Path] | None = None,
    use_entry_points: bool = True,
) -> PluginRegistry:
    """Discover and register plugins from search paths and entry points."""

    cfg = config or get_config()
    reg = registry or get_registry()

    if not getattr(cfg.plugins, "enabled", True):
        reg.load_errors.append(
            {"plugin": "*", "error": "plugins disabled in config", "fatal": False}
        )
        return reg

    dirs: list[Path] = []
    if search_paths:
        dirs.extend(Path(d) for d in search_paths)
    else:
        for d in getattr(cfg.plugins, "search_paths", []) or []:
            dirs.append(Path(d))

    for directory in dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.py")):
            if path.name.startswith("_"):
                continue
            try:
                module = _load_module_from_path(path)
                for cls in _plugin_classes(module):
                    reg.register(cls(cfg), replace=True)
            except Exception as exc:  # noqa: BLE001
                reg.load_errors.append(
                    {
                        "plugin": path.stem,
                        "error": str(exc),
                        "traceback": traceback.format_exc(limit=5),
                        "fatal": False,
                    }
                )

    if use_entry_points:
        try:
            from importlib.metadata import entry_points

            for ep in entry_points(group="mmd_mcp.plugins"):
                try:
                    obj = ep.load()
                    cls = obj if inspect.isclass(obj) else getattr(obj, "Plugin", None)
                    if cls is None or not issubclass(cls, MMDPlugin):
                        raise PluginError(
                            f"entry point {ep.name} does not resolve to an MMDPlugin subclass"
                        )
                    reg.register(cls(cfg), replace=True)
                except Exception as exc:  # noqa: BLE001
                    reg.load_errors.append(
                        {"plugin": ep.name, "error": str(exc), "fatal": False}
                    )
        except Exception:  # noqa: BLE001 - entry point machinery is best-effort
            pass

    reg.run_hooks("on_startup", cfg)
    return reg
