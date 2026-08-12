"""Twin safeguards: workspace sandboxing + explicit user approval gates.

Every code path that touches the filesystem or launches a process MUST go
through this module. There is no "trusted" bypass -- if you are writing a new
tool and you find yourself calling ``open(path, "wb")`` directly, you are doing
it wrong; call :func:`ensure_writable` first.
"""

from __future__ import annotations

import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import Config, get_config


class SecurityError(PermissionError):
    """Raised when an operation escapes the sandbox."""


class ApprovalRequired(RuntimeError):
    """Raised when an operation needs the user's explicit go-ahead.

    The MCP tool layer converts this into a structured payload rather than a
    hard error, so the LLM can relay the request to the human.
    """

    def __init__(self, request: "ApprovalRequest") -> None:
        super().__init__(
            f"User approval required for '{request.action}': {request.summary}"
        )
        self.request = request


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------

def _resolve(path: str | os.PathLike[str]) -> Path:
    """Resolve without requiring existence, collapsing ``..`` segments."""
    return Path(path).expanduser().absolute().resolve(strict=False)


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def writable_roots(config: Config | None = None) -> list[Path]:
    cfg = config or get_config()
    roots = [cfg.workspace.root, *cfg.workspace.extra_write_dirs]
    for extra in (cfg.render.output_dir, cfg.assets.index_db, cfg.assets.thumbnail_dir,
                  cfg.vision.screenshot_dir):
        if extra is None:
            continue
        roots.append(extra if extra.suffix == "" else extra.parent)
    if cfg.logging.file is not None:
        roots.append(cfg.logging.file.parent)
    return [_resolve(r) for r in roots]


def readable_roots(config: Config | None = None) -> list[Path]:
    cfg = config or get_config()
    roots = writable_roots(cfg)
    roots += [_resolve(p) for p in cfg.workspace.read_only_dirs]
    roots += [_resolve(p) for p in cfg.assets.library_roots]
    if cfg.mmd.exe_path is not None:
        roots.append(_resolve(cfg.mmd.exe_path).parent)
    for root in cfg.mmd.search_roots:
        roots.append(_resolve(root))
    return roots


def ensure_readable(path: str | os.PathLike[str], config: Config | None = None) -> Path:
    """Validate that *path* may be read; return its resolved form."""
    cfg = config or get_config()
    resolved = _resolve(path)
    for root in readable_roots(cfg):
        if _is_within(resolved, root) or resolved == root:
            return resolved
    raise SecurityError(
        f"Read denied: {resolved} is outside the configured workspace / asset roots. "
        f"Add it to workspace.read_only_dirs or assets.library_roots in config.yaml."
    )


def ensure_writable(
    path: str | os.PathLike[str],
    config: Config | None = None,
    *,
    create_parents: bool = True,
) -> Path:
    """Validate that *path* may be written; return its resolved form.

    Enforces three rules:
      1. the destination lives inside a writable root,
      2. the extension is on the allow-list,
      3. no symlink in the chain escapes the sandbox.
    """
    cfg = config or get_config()
    resolved = _resolve(path)

    suffix = resolved.suffix.lower()
    allowed = [e.lower() for e in cfg.workspace.allowed_write_extensions]
    if suffix and allowed and suffix not in allowed:
        raise SecurityError(
            f"Write denied: extension '{suffix}' is not in workspace.allowed_write_extensions."
        )

    for root in writable_roots(cfg):
        if _is_within(resolved, root):
            if create_parents:
                resolved.parent.mkdir(parents=True, exist_ok=True)
            return resolved

    raise SecurityError(
        f"Write denied: {resolved} is outside the workspace sandbox "
        f"({cfg.workspace.root}). This is a hard safety boundary."
    )


def check_write_size(num_bytes: int, config: Config | None = None) -> None:
    cfg = config or get_config()
    limit = cfg.workspace.max_write_size_mb * 1024 * 1024
    if num_bytes > limit:
        raise SecurityError(
            f"Write denied: {num_bytes / 1048576:.1f} MB exceeds "
            f"workspace.max_write_size_mb ({cfg.workspace.max_write_size_mb} MB)."
        )


def safe_write_bytes(
    path: str | os.PathLike[str],
    data: bytes,
    config: Config | None = None,
    *,
    backup: bool = True,
) -> Path:
    """Atomically write *data*, keeping a ``.bak`` of any previous content."""
    target = ensure_writable(path, config)
    check_write_size(len(data), config)
    if backup and target.exists():
        backup_path = target.with_suffix(target.suffix + ".bak")
        backup_path.write_bytes(target.read_bytes())
    tmp = target.with_name(target.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(target)
    return target


# ---------------------------------------------------------------------------
# Approval gate
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class ApprovalRequest:
    """A pending, user-visible description of a side effect."""

    token: str
    action: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    approved: bool = False

    def is_expired(self, ttl_sec: int) -> bool:
        return (time.time() - self.created_at) > ttl_sec

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": "approval_required",
            "approval_token": self.token,
            "action": self.action,
            "summary": self.summary,
            "details": self.details,
            # The tool names here must match what is actually registered in
            # mmd_mcp.main.META_TOOLS.  This text is the *only* instruction the
            # LLM gets for getting past a gate, so naming a tool that does not
            # exist strands every file write, render and project update behind a
            # tool-not-found error with no way to recover.
            "how_to_proceed": (
                "Show this summary to the user. If (and only if) they agree, call "
                "`approve_action` with this approval_token, then re-issue the "
                "original tool call with the same token. If they refuse, call "
                "`reject_action` with it."
            ),
        }


class ApprovalManager:
    """In-memory registry of pending approvals.

    Deliberately *not* persisted: a server restart invalidates every pending
    side effect, which is the safe default.
    """

    def __init__(self, config: Config | None = None) -> None:
        self._config = config
        self._pending: dict[str, ApprovalRequest] = {}

    @property
    def config(self) -> Config:
        return self._config or get_config()

    def requires(self, action: str) -> bool:
        cfg = self.config
        return cfg.approval.enabled and action in cfg.approval.require_for

    def request(
        self, action: str, summary: str, **details: Any
    ) -> ApprovalRequest:
        req = ApprovalRequest(
            token=secrets.token_urlsafe(12),
            action=action,
            summary=summary,
            details=details,
        )
        self._pending[req.token] = req
        return req

    def approve(self, token: str) -> ApprovalRequest:
        req = self._pending.get(token)
        if req is None:
            raise SecurityError(f"Unknown approval token: {token}")
        if req.is_expired(self.config.approval.token_ttl_sec):
            self._pending.pop(token, None)
            raise SecurityError(
                f"Approval token expired after {self.config.approval.token_ttl_sec}s; "
                "please re-request the operation."
            )
        req.approved = True
        return req

    def reject(self, token: str) -> None:
        self._pending.pop(token, None)

    def consume(self, token: str | None, action: str) -> bool:
        """Return True when *token* authorises *action* (and burn it)."""
        if token is None:
            return False
        req = self._pending.get(token)
        if req is None or not req.approved or req.action != action:
            return False
        if req.is_expired(self.config.approval.token_ttl_sec):
            self._pending.pop(token, None)
            return False
        self._pending.pop(token, None)
        return True

    def pending(self) -> list[ApprovalRequest]:
        ttl = self.config.approval.token_ttl_sec
        expired = [t for t, r in self._pending.items() if r.is_expired(ttl)]
        for token in expired:
            self._pending.pop(token, None)
        return list(self._pending.values())

    def guard(
        self,
        action: str,
        summary: str,
        approval_token: str | None = None,
        **details: Any,
    ) -> None:
        """Raise :class:`ApprovalRequired` unless the action is authorised."""
        if not self.requires(action):
            return
        if self.consume(approval_token, action):
            return
        raise ApprovalRequired(self.request(action, summary, **details))


_MANAGER: ApprovalManager | None = None


def get_approval_manager() -> ApprovalManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = ApprovalManager()
    return _MANAGER


def reset_approval_manager(config: Config | None = None) -> ApprovalManager:
    """Testing helper -- drop every pending approval."""
    global _MANAGER
    _MANAGER = ApprovalManager(config)
    return _MANAGER


def describe_paths(paths: Iterable[str | os.PathLike[str]]) -> list[str]:
    return [str(_resolve(p)) for p in paths]
