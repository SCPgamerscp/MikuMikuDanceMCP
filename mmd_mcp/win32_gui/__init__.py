"""MMD process discovery, Win32 GUI automation and screen-based evaluation.

Every module here imports its Windows dependencies lazily so the package stays
importable (and unit-testable) on Linux/macOS CI. Call :func:`is_supported`
before using anything that actually drives the GUI.
"""

from __future__ import annotations

import sys

from . import process_control, vision, win32_api

__all__ = ["process_control", "win32_api", "vision", "is_supported"]


def is_supported() -> bool:
    """True when GUI automation can actually run on this machine."""
    return sys.platform == "win32"
