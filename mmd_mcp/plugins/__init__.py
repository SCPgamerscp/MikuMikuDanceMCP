"""Plugin system for third-party and AI-agent extensions.

See :mod:`mmd_mcp.plugins.base_plugin` for the contract.  Minimal example::

    from mmd_mcp.plugins import MMDPlugin, tool, hook

    class GreetPlugin(MMDPlugin):
        name = "greet"
        description = "Says hello"

        @tool(description="Greet a model by name")
        def greet(self, name: str) -> str:
            return f"Hello, {name}!"

        @hook("before_motion_save")
        def stamp(self, motion, path):
            motion.model_name = motion.model_name or "unnamed"
            return motion

Drop that file into ``plugins.search_paths`` (see config.yaml) and it is loaded
on server start.
"""

from __future__ import annotations

from .base_plugin import (
    HOOK_POINTS,
    MMDPlugin,
    PluginError,
    PluginHook,
    PluginRegistry,
    PluginTool,
    get_registry,
    hook,
    load_plugins,
    reset_registry,
    tool,
)

__all__ = [
    "HOOK_POINTS",
    "MMDPlugin",
    "PluginError",
    "PluginHook",
    "PluginRegistry",
    "PluginTool",
    "get_registry",
    "hook",
    "load_plugins",
    "reset_registry",
    "tool",
]
