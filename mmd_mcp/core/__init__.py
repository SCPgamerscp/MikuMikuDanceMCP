"""3D math, motion algebra and scene direction.

Everything in this package is pure Python/numpy and depends only on
:mod:`mmd_mcp.parsers`.  No Windows APIs, no subprocess (except ``render``,
which shells out to FFmpeg), no MCP.  That is what makes it unit-testable on
any platform and safe for independent AI agents to extend module by module.
"""

from __future__ import annotations

from . import (
    bone_names,
    camera,
    collision,
    ik_solver,
    lighting,
    math_3d,
    motion_builder,
    render,
    retarget,
    scene,
)

__all__ = [
    "bone_names",
    "camera",
    "collision",
    "ik_solver",
    "lighting",
    "math_3d",
    "motion_builder",
    "render",
    "retarget",
    "scene",
]
