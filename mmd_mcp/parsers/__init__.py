"""Binary format parsers for the MMD ecosystem.

This layer is *pure I/O + data model*: no 3D math, no Win32, no MCP. Anything
here must be importable on Linux/macOS so CI can test it.
"""

from __future__ import annotations

from .vmd_parser import (
    BoneFrame,
    CameraFrame,
    LightFrame,
    MorphFrame,
    SelfShadowFrame,
    ShowIKFrame,
    VmdMotion,
    read_vmd,
    write_vmd,
)
from .pmx_parser import PmxBone, PmxModel, PmxMorph, read_pmx, read_pmx_header
from .pmm_parser import PmmProject, read_pmm, patch_pmm

__all__ = [
    "BoneFrame",
    "MorphFrame",
    "CameraFrame",
    "LightFrame",
    "SelfShadowFrame",
    "ShowIKFrame",
    "VmdMotion",
    "read_vmd",
    "write_vmd",
    "PmxModel",
    "PmxBone",
    "PmxMorph",
    "read_pmx",
    "read_pmx_header",
    "PmmProject",
    "read_pmm",
    "patch_pmm",
]
