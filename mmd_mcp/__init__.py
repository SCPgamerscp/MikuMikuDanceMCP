"""mmd-mcp-server -- an MCP server that drives MikuMikuDance from an LLM.

The package is deliberately layered so that independent agents (human or AI)
can work on one domain without breaking the others:

    parsers/        pure binary I/O            (no deps on core/ or win32_gui/)
    core/           3D math & motion algebra   (depends only on parsers/)
    audio_sync/     audio -> timeline          (depends only on parsers/)
    asset_manager/  local library index        (depends only on parsers/)
    win32_gui/      MMD process automation     (Windows only, isolated)
    mcp_tools/      LLM-facing tool surface    (depends on everything above)

Nothing below ``mcp_tools`` is allowed to import ``mcp_tools``.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
