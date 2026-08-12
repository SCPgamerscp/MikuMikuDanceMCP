"""Gatekeeping for the end-to-end suite.

Everything under ``tests/e2e`` drives a **real** MikuMikuDance install: it moves
the mouse, sends keystrokes into a live window and writes files that a human
will open afterwards.  That has two consequences for how it is wired up.

First, it must never run by accident.  A stray ``pytest`` on a developer's
Windows box should not start hammering keys into whatever window happens to be
focused.  So these tests are skipped unless ``MMD_MCP_E2E=1`` is set *and* the
platform is Windows *and* MMD can actually be found.

Second, when it does run, the artefacts have to survive.  Unit tests use
``tmp_path`` and throw everything away; here the whole point is that somebody
loads ``e2e_output/*.vmd`` into MMD and looks at it.  The :func:`e2e_workspace`
fixture therefore writes to a stable, inspectable folder.

Run it deliberately:

    set MMD_MCP_E2E=1
    pytest tests/e2e -v -m e2e
"""

from __future__ import annotations

import os
import platform
from pathlib import Path

import pytest

E2E_ENV_VAR = "MMD_MCP_E2E"
OUTPUT_ENV_VAR = "MMD_MCP_E2E_OUTPUT"


def e2e_enabled() -> bool:
    return os.environ.get(E2E_ENV_VAR, "").strip().lower() in {"1", "true", "yes", "on"}


_HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    """Skip this directory unless it was explicitly asked for.

    Done here rather than with a decorator on every test so that a newly added
    e2e test is opted *out* by default. Getting that backwards means the first
    CI run on a Windows agent starts typing into a random window.

    The path check matters: a ``conftest.py`` hook still fires for the *whole*
    session, not just its own directory, so without it a plain ``pytest`` at the
    repo root skipped all 1700 unit tests too -- a green run that had verified
    nothing, which is the most dangerous failure mode a test suite has.
    """

    if e2e_enabled():
        return

    skip = pytest.mark.skip(
        reason=(
            f"end-to-end tests drive a real MikuMikuDance install; "
            f"set {E2E_ENV_VAR}=1 to run them"
        )
    )
    for item in items:
        try:
            Path(str(item.fspath)).resolve().relative_to(_HERE)
        except ValueError:
            continue
        item.add_marker(skip)


@pytest.fixture(scope="session")
def windows_only():
    if platform.system() != "Windows":
        pytest.skip("MikuMikuDance only runs on Windows")


@pytest.fixture(scope="session")
def mmd_available(windows_only):
    """The discovered MikuMikuDance.exe, or a skip explaining how to point at it."""

    from mmd_mcp.win32_gui import process_control

    found = process_control.discover_mmd()
    if not found:
        pytest.skip(
            "MikuMikuDance.exe was not found. Set mmd.exe_path in config.yaml "
            "or install MMD under one of the configured search roots."
        )
    return found[0]


@pytest.fixture(scope="session")
def e2e_output_dir() -> Path:
    """A folder that deliberately outlives the test run.

    These artefacts exist to be opened in MMD by a person; deleting them at
    teardown would make the suite unable to demonstrate the thing it verifies.
    """

    root = Path(os.environ.get(OUTPUT_ENV_VAR) or (Path.cwd() / "e2e_output"))
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def e2e_workspace(e2e_output_dir):
    """A real config whose sandbox points at the durable output folder."""

    from mmd_mcp.config import Config, get_config, set_config
    from mmd_mcp.security import reset_approval_manager

    previous = get_config()
    cfg = Config.from_dict({"workspace": {"root": str(e2e_output_dir)}})
    cfg.ensure_directories()
    set_config(cfg)
    reset_approval_manager(cfg)
    yield cfg
    set_config(previous)
    reset_approval_manager(previous)


@pytest.fixture
def consent():
    """Approve a gated tool the way a consenting human would.

    Deliberately explicit rather than a global auto-approve: an e2e run writes
    real files and can launch a real process, so each call site has to opt in.
    """

    from mmd_mcp.main import approve_action

    def _run(func, *args, **kwargs):
        first = func(*args, **kwargs)
        assert first.get("status") == "approval_required", f"expected a gate, got {first}"
        token = first["approval_token"]
        approve_action(token)
        return func(*args, approval_token=token, **kwargs)

    return _run
