"""Shared pytest fixtures.

Every test that touches the filesystem runs against a throwaway workspace, so
the sandbox in :mod:`mmd_mcp.security` is exercised for real instead of being
bypassed -- if a code path tries to write outside the workspace, the test suite
is where we want to find out.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the repo importable when pytest is invoked from anywhere.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmd_mcp.config import Config, get_config, set_config  # noqa: E402
from mmd_mcp.security import reset_approval_manager  # noqa: E402

pytest_plugins = ("tests.mocks.fixtures",)


@pytest.fixture
def workspace(tmp_path: Path) -> Config:
    """A fresh config whose workspace root is *tmp_path*, installed globally.

    Also resets the approval manager and the motion-handle cache so tests never
    leak state into one another.
    """

    previous = get_config()
    cfg = Config.from_dict(
        {
            "workspace": {"root": str(tmp_path / "ws")},
            "assets": {"library_roots": [str(tmp_path / "library")]},
            "plugins": {"search_paths": [str(tmp_path / "plugins")]},
        }
    )
    cfg.ensure_directories()
    (tmp_path / "library").mkdir(parents=True, exist_ok=True)
    set_config(cfg)
    reset_approval_manager(cfg)

    from mmd_mcp.mcp_tools import low_level_tools

    low_level_tools.clear_motions()

    yield cfg

    low_level_tools.clear_motions()
    set_config(previous)
    reset_approval_manager(previous)


@pytest.fixture
def approve():
    """Helper: run an approval-gated tool by auto-approving its first request.

    Mirrors what a consenting user does -- call, read the prompt, approve, retry.
    """

    from mmd_mcp.main import approve_action

    def _run(func, *args, **kwargs):
        first = func(*args, **kwargs)
        assert first.get("status") == "approval_required", f"expected a gate, got {first}"
        token = first["approval_token"]
        approve_action(token)
        return func(*args, approval_token=token, **kwargs)

    return _run
