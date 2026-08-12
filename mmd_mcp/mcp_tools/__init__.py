"""The LLM-facing tool surface.

Two tiers, both usable in the same session:

* :mod:`.high_level_tools` -- one natural-language intent per call
  (``produce_script``, ``produce_pv``, ``generate_camera_work``).
* :mod:`.low_level_tools`  -- one MMD primitive per call
  (``add_bone_keyframe``, ``set_interpolation``, ``set_light``).

Plus :mod:`.asset_tools` for library search and :mod:`.mmd_control_tools` for
driving a live MMD instance on Windows.

Every tool returns a plain dict.  See :mod:`._common` for the three result
shapes and why exceptions never escape this layer.
"""

from __future__ import annotations

from . import _common, asset_tools, high_level_tools, low_level_tools, mmd_control_tools
from ._common import clear_progress_sink, fail, ok, progress, set_progress_sink

ALL_TOOLS: dict = {
    **high_level_tools.HIGH_LEVEL_TOOLS,
    **low_level_tools.LOW_LEVEL_TOOLS,
    **asset_tools.ASSET_TOOLS,
    **mmd_control_tools.MMD_CONTROL_TOOLS,
}

__all__ = [
    "ALL_TOOLS",
    "_common",
    "asset_tools",
    "clear_progress_sink",
    "fail",
    "high_level_tools",
    "low_level_tools",
    "mmd_control_tools",
    "ok",
    "progress",
    "set_progress_sink",
]
