"""Tests for :mod:`mmd_mcp.security` -- the twin safeguards.

Spec section 5 mandates two independent protections, and they must both hold
even when the other one is bypassed:

1. **Workspace sandboxing.**  Nothing outside the configured roots may be
   written, ever, under any argument the LLM can construct.
2. **Explicit user approval.**  Destructive actions stop and ask first.

This file is deliberately adversarial.  Most of it consists of the specific
attacks a confused (or prompt-injected) model would actually attempt: ``..``
traversal, absolute paths, symlinks pointing outward, token replay, and
approving one action to authorise a different one.
"""

from __future__ import annotations

import os
import time

import pytest

from mmd_mcp import security
from mmd_mcp.config import Config, set_config
from mmd_mcp.security import (
    ApprovalManager,
    ApprovalRequired,
    SecurityError,
    ensure_readable,
    ensure_writable,
    safe_write_bytes,
)

# ---------------------------------------------------------------------------
# Sandbox: what is inside
# ---------------------------------------------------------------------------


def test_a_path_inside_the_workspace_is_allowed(workspace):
    target = workspace.workspace.root / "motions" / "dance.vmd"
    assert ensure_writable(target) == target.resolve()


def test_missing_parent_directories_are_created_on_demand(workspace):
    target = workspace.workspace.root / "a" / "b" / "c" / "out.vmd"
    ensure_writable(target)
    assert target.parent.is_dir()


def test_parent_creation_can_be_declined(workspace):
    target = workspace.workspace.root / "nope" / "out.vmd"
    ensure_writable(target, create_parents=False)
    assert not target.parent.exists()


def test_the_workspace_root_itself_is_readable(workspace):
    assert ensure_readable(workspace.workspace.root) == workspace.workspace.root.resolve()


def test_configured_asset_libraries_are_readable_but_not_writable(tmp_path):
    library = tmp_path / "library"
    library.mkdir()
    cfg = Config.from_dict(
        {"workspace": {"root": str(tmp_path / "ws")}, "assets": {"library_roots": [str(library)]}}
    )
    cfg.ensure_directories()
    set_config(cfg)

    # Read-only by design: the user's model collection is not ours to modify.
    assert ensure_readable(library / "miku.pmx")
    with pytest.raises(SecurityError):
        ensure_writable(library / "miku.pmx")


def test_extra_write_dirs_widen_the_sandbox_deliberately(tmp_path):
    extra = tmp_path / "renders"
    cfg = Config.from_dict(
        {
            "workspace": {
                "root": str(tmp_path / "ws"),
                "extra_write_dirs": [str(extra)],
            }
        }
    )
    cfg.ensure_directories()
    set_config(cfg)
    assert ensure_writable(extra / "out.mp4")


# ---------------------------------------------------------------------------
# Sandbox: what is outside
# ---------------------------------------------------------------------------


def test_an_absolute_path_outside_the_workspace_is_refused(workspace, tmp_path):
    with pytest.raises(SecurityError):
        ensure_writable(tmp_path / "escape.vmd")


def test_dot_dot_traversal_cannot_climb_out(workspace):
    """The single most likely escape attempt, and it must be collapsed first."""
    sneaky = workspace.workspace.root / ".." / ".." / "etc" / "passwd.txt"
    with pytest.raises(SecurityError):
        ensure_writable(sneaky)


def test_a_deeply_nested_traversal_is_also_refused(workspace):
    sneaky = workspace.workspace.root / "motions" / ".." / ".." / ".." / "out.vmd"
    with pytest.raises(SecurityError):
        ensure_writable(sneaky)


def test_traversal_that_stays_inside_is_still_allowed(workspace):
    """Rejecting '..' outright would be over-strict; only escapes matter."""
    fine = workspace.workspace.root / "motions" / ".." / "out.vmd"
    assert ensure_writable(fine) == (workspace.workspace.root / "out.vmd").resolve()


def test_the_system_root_is_never_writable(workspace):
    with pytest.raises(SecurityError):
        ensure_writable("/tmp/definitely_not_ours.vmd")


def test_a_home_relative_path_is_expanded_before_the_check(workspace):
    """``~/x.vmd`` must not slip through as a literal relative filename."""
    with pytest.raises(SecurityError):
        ensure_writable("~/mmd_escape_attempt.vmd")


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics")
def test_a_symlink_pointing_out_of_the_sandbox_is_refused(workspace, tmp_path):
    """Otherwise a single crafted link turns the whole disk into the workspace."""
    outside = tmp_path / "outside"
    outside.mkdir()
    link = workspace.workspace.root / "escape_hatch"
    link.symlink_to(outside, target_is_directory=True)

    with pytest.raises(SecurityError):
        ensure_writable(link / "payload.vmd")


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics")
def test_a_symlink_that_stays_inside_the_sandbox_is_fine(workspace):
    inner = workspace.workspace.root / "real"
    inner.mkdir(parents=True, exist_ok=True)
    link = workspace.workspace.root / "alias"
    link.symlink_to(inner, target_is_directory=True)
    assert ensure_writable(link / "ok.vmd")


def test_reading_outside_every_configured_root_is_refused(workspace, tmp_path):
    with pytest.raises(SecurityError):
        ensure_readable(tmp_path / "someone_elses_model.pmx")


def test_the_read_denial_says_how_to_fix_it(workspace, tmp_path):
    """A dead end is useless; the user must learn which setting to change."""
    with pytest.raises(SecurityError) as excinfo:
        ensure_readable(tmp_path / "model.pmx")
    message = str(excinfo.value)
    assert "read_only_dirs" in message or "library_roots" in message


def test_the_write_denial_names_the_workspace_it_enforced(workspace, tmp_path):
    with pytest.raises(SecurityError) as excinfo:
        ensure_writable(tmp_path / "x.vmd")
    assert str(workspace.workspace.root) in str(excinfo.value)


# ---------------------------------------------------------------------------
# Extension allow-list
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ext", [".vmd", ".pmm", ".png", ".mp4", ".json", ".txt"])
def test_expected_output_extensions_are_permitted(workspace, ext):
    assert ensure_writable(workspace.workspace.root / f"out{ext}")


@pytest.mark.parametrize("ext", [".exe", ".dll", ".bat", ".ps1", ".sh", ".py"])
def test_executable_extensions_are_refused_inside_the_workspace(workspace, ext):
    """Sandboxing the *location* is not enough if we can drop a payload in it."""
    with pytest.raises(SecurityError):
        ensure_writable(workspace.workspace.root / f"payload{ext}")


def test_the_extension_check_is_case_insensitive(workspace):
    assert ensure_writable(workspace.workspace.root / "OUT.VMD")
    with pytest.raises(SecurityError):
        ensure_writable(workspace.workspace.root / "PAYLOAD.EXE")


def test_the_extension_check_uses_the_final_suffix(workspace):
    """``motion.vmd.exe`` is an executable, whatever it is trying to look like."""
    with pytest.raises(SecurityError):
        ensure_writable(workspace.workspace.root / "motion.vmd.exe")


def test_an_extensionless_path_is_treated_as_a_directory_and_allowed(workspace):
    assert ensure_writable(workspace.workspace.root / "subdir")


# ---------------------------------------------------------------------------
# Size limit
# ---------------------------------------------------------------------------


def test_a_normal_write_is_under_the_limit(workspace):
    security.check_write_size(1024)


def test_an_absurd_write_is_refused(workspace):
    """A runaway motion generator filling the disk is a real failure mode."""
    limit_bytes = workspace.workspace.max_write_size_mb * 1024 * 1024
    with pytest.raises(SecurityError):
        security.check_write_size(limit_bytes + 1)


def test_the_size_limit_is_configurable(tmp_path):
    cfg = Config.from_dict(
        {"workspace": {"root": str(tmp_path / "ws"), "max_write_size_mb": 1}}
    )
    cfg.ensure_directories()
    set_config(cfg)
    security.check_write_size(1024)
    with pytest.raises(SecurityError):
        security.check_write_size(2 * 1024 * 1024)


def test_the_size_error_reports_both_numbers(workspace):
    limit = workspace.workspace.max_write_size_mb
    with pytest.raises(SecurityError) as excinfo:
        security.check_write_size(limit * 1024 * 1024 * 2)
    assert str(limit) in str(excinfo.value)


# ---------------------------------------------------------------------------
# safe_write_bytes
# ---------------------------------------------------------------------------


def test_safe_write_creates_the_file(workspace):
    target = safe_write_bytes(workspace.workspace.root / "a.vmd", b"hello")
    assert target.read_bytes() == b"hello"


def test_safe_write_backs_up_the_previous_content(workspace):
    """Overwriting a user's hand-tuned motion without a backup is unforgivable."""
    path = workspace.workspace.root / "a.vmd"
    safe_write_bytes(path, b"original")
    safe_write_bytes(path, b"replacement")

    assert path.read_bytes() == b"replacement"
    assert path.with_suffix(".vmd.bak").read_bytes() == b"original"


def test_backups_can_be_switched_off_for_generated_intermediates(workspace):
    path = workspace.workspace.root / "a.vmd"
    safe_write_bytes(path, b"one")
    safe_write_bytes(path, b"two", backup=False)
    assert not path.with_suffix(".vmd.bak").exists()


def test_the_first_write_creates_no_backup(workspace):
    path = workspace.workspace.root / "fresh.vmd"
    safe_write_bytes(path, b"data")
    assert not path.with_suffix(".vmd.bak").exists()


def test_safe_write_leaves_no_temporary_file_behind(workspace):
    root = workspace.workspace.root
    safe_write_bytes(root / "a.vmd", b"data")
    assert not any(p.name.startswith("a.vmd.tmp") for p in root.iterdir())


def test_safe_write_enforces_the_sandbox_too(workspace, tmp_path):
    """The convenience wrapper must not be a way around ensure_writable."""
    with pytest.raises(SecurityError):
        safe_write_bytes(tmp_path / "escape.vmd", b"data")


def test_safe_write_enforces_the_size_limit_too(tmp_path):
    cfg = Config.from_dict(
        {"workspace": {"root": str(tmp_path / "ws"), "max_write_size_mb": 1}}
    )
    cfg.ensure_directories()
    set_config(cfg)
    with pytest.raises(SecurityError):
        safe_write_bytes(cfg.workspace.root / "big.vmd", b"x" * (2 * 1024 * 1024))


# ---------------------------------------------------------------------------
# Approval gate
# ---------------------------------------------------------------------------


@pytest.fixture
def manager(workspace) -> ApprovalManager:
    return security.reset_approval_manager(workspace)


@pytest.mark.parametrize(
    "action", ["file_write", "project_update", "render", "process_launch", "pose_fix"]
)
def test_every_action_the_spec_names_is_gated_by_default(manager, action):
    """Spec 5 enumerates exactly these five; none may be silently ungated."""
    assert manager.requires(action)


def test_a_harmless_action_is_not_gated(manager):
    """Gating reads would make the server unusable and train users to click yes."""
    assert not manager.requires("read_file")
    assert not manager.requires("analyze_motion")


def test_an_ungated_action_passes_straight_through(manager):
    manager.guard("analyze_motion", "just looking")   # must not raise


def test_a_gated_action_stops_and_asks(manager):
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("file_write", "overwrite dance.vmd")
    assert excinfo.value.request.action == "file_write"
    assert "dance.vmd" in excinfo.value.request.summary


def test_the_approval_payload_tells_the_llm_exactly_what_to_do_next(manager):
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("render", "encode 3200 frames to MP4")
    payload = excinfo.value.request.to_payload()

    assert payload["status"] == "approval_required"
    assert payload["approval_token"]
    assert payload["action"] == "render"
    assert "user" in payload["how_to_proceed"].lower()


def test_details_are_carried_through_so_the_user_can_actually_judge(manager):
    """'Approve this render?' is not consent; the user needs the specifics."""
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard(
            "render", "encode to MP4", output="/ws/out.mp4", frames=3200, codec="h264"
        )
    details = excinfo.value.request.details
    assert details["output"] == "/ws/out.mp4"
    assert details["frames"] == 3200


def test_the_happy_path_is_request_then_approve_then_retry(manager):
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("file_write", "save dance.vmd")
    token = excinfo.value.request.token

    manager.approve(token)
    manager.guard("file_write", "save dance.vmd", approval_token=token)  # must not raise


def test_an_unapproved_token_does_not_authorise_anything(manager):
    """Merely *having* a token is not consent -- the user must say yes."""
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("file_write", "save")
    token = excinfo.value.request.token

    with pytest.raises(ApprovalRequired):
        manager.guard("file_write", "save", approval_token=token)


def test_a_token_is_single_use(manager):
    """Otherwise one 'yes' silently authorises an unbounded number of writes."""
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("file_write", "save a.vmd")
    token = excinfo.value.request.token
    manager.approve(token)
    manager.guard("file_write", "save a.vmd", approval_token=token)

    with pytest.raises(ApprovalRequired):
        manager.guard("file_write", "save b.vmd", approval_token=token)


def test_a_token_only_authorises_the_action_it_was_issued_for(manager):
    """Approving a save must never be redeemable as approval to launch MMD."""
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("file_write", "save a.vmd")
    token = excinfo.value.request.token
    manager.approve(token)

    with pytest.raises(ApprovalRequired):
        manager.guard("process_launch", "start MikuMikuDance.exe", approval_token=token)


def test_a_forged_token_is_rejected(manager):
    with pytest.raises(ApprovalRequired):
        manager.guard("file_write", "save", approval_token="totally-legit-token")


def test_approving_an_unknown_token_is_an_error_not_a_silent_success(manager):
    with pytest.raises(SecurityError):
        manager.approve("no-such-token")


def test_rejecting_a_token_destroys_it(manager):
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("render", "encode")
    token = excinfo.value.request.token

    manager.reject(token)
    with pytest.raises(SecurityError):
        manager.approve(token)


def test_rejecting_an_unknown_token_is_harmless(manager):
    manager.reject("never-existed")   # must not raise


def test_tokens_expire(manager, monkeypatch):
    """A stale 'yes' from an hour ago is not consent for what happens now."""
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("file_write", "save")
    request = excinfo.value.request
    manager.approve(request.token)

    ttl = manager.config.approval.token_ttl_sec
    monkeypatch.setattr(time, "time", lambda: request.created_at + ttl + 1)

    with pytest.raises(ApprovalRequired):
        manager.guard("file_write", "save", approval_token=request.token)


def test_approving_an_already_expired_token_fails_loudly(manager, monkeypatch):
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("render", "encode")
    request = excinfo.value.request

    ttl = manager.config.approval.token_ttl_sec
    monkeypatch.setattr(time, "time", lambda: request.created_at + ttl + 1)

    with pytest.raises(SecurityError) as err:
        manager.approve(request.token)
    assert "expired" in str(err.value)


def test_pending_lists_outstanding_requests(manager):
    for summary in ("save a.vmd", "save b.vmd"):
        with pytest.raises(ApprovalRequired):
            manager.guard("file_write", summary)
    assert {r.summary for r in manager.pending()} == {"save a.vmd", "save b.vmd"}


def test_pending_forgets_expired_requests(manager, monkeypatch):
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("file_write", "save")
    created = excinfo.value.request.created_at

    monkeypatch.setattr(
        time, "time", lambda: created + manager.config.approval.token_ttl_sec + 1
    )
    assert manager.pending() == []


def test_consumed_requests_leave_the_pending_list(manager):
    with pytest.raises(ApprovalRequired) as excinfo:
        manager.guard("file_write", "save")
    token = excinfo.value.request.token
    manager.approve(token)
    manager.guard("file_write", "save", approval_token=token)
    assert manager.pending() == []


def test_each_request_gets_a_distinct_unguessable_token(manager):
    tokens = set()
    for i in range(25):
        with pytest.raises(ApprovalRequired) as excinfo:
            manager.guard("file_write", f"save {i}.vmd")
        tokens.add(excinfo.value.request.token)
    assert len(tokens) == 25
    assert all(len(t) >= 12 for t in tokens), "short tokens are brute-forceable"


def test_approvals_do_not_survive_a_server_restart(workspace):
    """A restart must invalidate everything pending -- the safe default."""
    mgr = security.reset_approval_manager(workspace)
    with pytest.raises(ApprovalRequired) as excinfo:
        mgr.guard("render", "encode")
    token = excinfo.value.request.token
    mgr.approve(token)

    restarted = security.reset_approval_manager(workspace)
    with pytest.raises(ApprovalRequired):
        restarted.guard("render", "encode", approval_token=token)


def test_the_gate_can_be_disabled_wholesale_for_headless_batch_use(tmp_path):
    """Opt-out must be an explicit config choice, never a default."""
    cfg = Config.from_dict(
        {"workspace": {"root": str(tmp_path / "ws")}, "approval": {"enabled": False}}
    )
    cfg.ensure_directories()
    set_config(cfg)
    mgr = security.reset_approval_manager(cfg)
    for action in ("file_write", "render", "process_launch"):
        mgr.guard(action, "batch run")   # must not raise


def test_the_gated_action_list_is_configurable(tmp_path):
    cfg = Config.from_dict(
        {
            "workspace": {"root": str(tmp_path / "ws")},
            "approval": {"require_for": ["render"]},
        }
    )
    cfg.ensure_directories()
    set_config(cfg)
    mgr = security.reset_approval_manager(cfg)

    mgr.guard("file_write", "save")           # no longer gated
    with pytest.raises(ApprovalRequired):
        mgr.guard("render", "encode")


def test_the_global_manager_is_a_singleton_until_reset(workspace):
    first = security.get_approval_manager()
    assert security.get_approval_manager() is first
    assert security.reset_approval_manager(workspace) is not first


def test_describe_paths_resolves_for_display(workspace):
    """The approval summary must show the real target, not a relative alias."""
    shown = security.describe_paths([workspace.workspace.root / "motions" / ".." / "a.vmd"])
    assert shown == [str((workspace.workspace.root / "a.vmd").resolve())]
    assert ".." not in shown[0]
