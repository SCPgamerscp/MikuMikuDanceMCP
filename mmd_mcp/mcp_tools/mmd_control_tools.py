"""Tools that drive a live MikuMikuDance instance (Windows only).

This is the second half of the spec's hybrid model.  The parser tools are fast
and platform-independent but can only touch what a file format can express; the
tools here reach the rest -- loading a model, toggling physics, opening the MME
panel, taking a screenshot for the vision loop.

Every tool degrades gracefully off-Windows: it returns
``{"ok": false, "category": "unsupported"}`` with an explanation rather than
raising, so an LLM working on a Linux box gets a clear answer instead of a
traceback.  That is also what makes this module importable in CI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import get_config
from ..win32_gui import is_supported, process_control, vision, win32_api
from ._common import (
    ToolError,
    fail,
    ok,
    progress,
    resolve_input_path,
    resolve_output_path,
    tool_result,
)

__all__ = [
    "mmd_status",
    "launch_mmd",
    "stop_mmd",
    "find_mmd_installation",
    "send_mmd_command",
    "set_mmd_frame",
    "capture_mmd_screenshot",
    "list_mmd_menus",
    "evaluate_screenshot",
    "vision_feedback_prompt",
    "MMD_CONTROL_TOOLS",
]


_UNSUPPORTED_HINT = (
    "MMD automation requires Windows with MikuMikuDance installed and the [win32] "
    "extra (pip install 'mmd-mcp-server[win32]'). On other platforms you can still "
    "use every parser, motion, camera, lighting and audio tool -- generate .vmd files "
    "here and load them in MMD manually."
)


def _guard_platform() -> dict | None:
    if is_supported():
        return None
    return fail(
        "MMD process control is only available on Windows",
        hint=_UNSUPPORTED_HINT,
        category="unsupported",
        platform_supported=False,
    )


@tool_result
def mmd_status() -> dict:
    """Is MMD running?  Returns pid, window handle, memory and responsiveness."""

    guard = _guard_platform()
    if guard:
        return guard
    info = process_control.get_status()
    payload = info.to_dict()
    payload["watchdog"] = process_control.watchdog_check()
    return ok(**payload)


@tool_result
def find_mmd_installation() -> dict:
    """Auto-discover MikuMikuDance.exe (config, running process, registry, scan)."""

    guard = _guard_platform()
    if guard:
        return guard
    candidates = process_control.discover_mmd()
    return ok(
        found=len(candidates),
        candidates=[str(p) for p in candidates],
        selected=str(candidates[0]) if candidates else None,
        hint=(
            "" if candidates else
            "Set mmd.exe_path in config.yaml, or add the install folder to mmd.search_roots."
        ),
        ffmpeg=str(process_control.find_ffmpeg() or ""),
    )


@tool_result
def launch_mmd(*, approval_token: str | None = None, wait_for_window: bool = True) -> dict:
    """Start MikuMikuDance.  **Requires user approval** (spec: process launch)."""

    guard = _guard_platform()
    if guard:
        return guard
    progress("MMD起動中", 0.3)
    info = process_control.launch_mmd(
        approval_token=approval_token, wait_for_window=wait_for_window
    )
    progress("MMD起動中", 1.0, "ready")
    return ok(**info.to_dict())


@tool_result
def stop_mmd(*, approval_token: str | None = None, force: bool = False) -> dict:
    """Close MMD.  **Requires user approval** -- unsaved project work would be lost."""

    guard = _guard_platform()
    if guard:
        return guard
    return ok(**process_control.stop_mmd(approval_token=approval_token, force=force))


@tool_result
def send_mmd_command(
    command: str,
    *,
    text: str | None = None,
    key: str | None = None,
    modifiers: Any = None,
) -> dict:
    """Send a menu command or keystroke to MMD's window.

    ``command`` is a menu path such as ``file.open``, ``edit.undo``,
    ``play.play`` -- call ``list_mmd_menus()`` to see what the running build
    actually offers, since menu layout differs between MMD versions and locales.
    Use ``command="key"`` with ``key=``/``modifiers=`` to send a raw keystroke.
    """

    guard = _guard_platform()
    if guard:
        return guard

    window = win32_api.require_mmd_window()

    if command == "key":
        if not key:
            raise ToolError("command='key' needs key=", hint="e.g. key='S', modifiers=['ctrl']")
        mods = tuple(modifiers or ())
        return ok(
            **win32_api.safe_call(win32_api.send_key, key, modifiers=mods),
            window=window.to_dict(),
        )

    if command == "text":
        if text is None:
            raise ToolError("command='text' needs text=")
        return ok(**win32_api.safe_call(win32_api.send_text, text))

    if command not in win32_api.MENU_SHORTCUTS:
        raise ToolError(
            f"unknown command {command!r}",
            hint="Use list_mmd_menus() to discover paths, or command='key' for raw keystrokes.",
            known_commands=sorted(win32_api.MENU_SHORTCUTS),
        )

    return ok(
        **win32_api.safe_call(win32_api.invoke_menu, command, handle=window.handle),
        command=command,
    )


@tool_result
def set_mmd_frame(frame: int) -> dict:
    """Move MMD's timeline to a specific frame."""

    guard = _guard_platform()
    if guard:
        return guard
    return ok(**win32_api.safe_call(win32_api.set_frame, int(frame)), frame=int(frame))


@tool_result
def capture_mmd_screenshot(output_path: str | None = None) -> dict:
    """Screenshot MMD's window -- the input to the vision-feedback loop."""

    guard = _guard_platform()
    if guard:
        return guard
    target = (
        str(resolve_output_path(output_path, default_subdir="screenshots", default_suffix=".png"))
        if output_path else None
    )
    result = win32_api.safe_call(win32_api.screenshot_window, output_path=target)
    return ok(**result)


@tool_result
def list_mmd_menus(*, max_depth: int = 2) -> dict:
    """Walk MMD's real menu tree.  Use this instead of guessing menu paths."""

    guard = _guard_platform()
    if guard:
        return guard
    window = win32_api.require_mmd_window()
    return ok(
        window=window.to_dict(),
        menus=win32_api.list_menus(window.handle, max_depth=int(max_depth)),
        shortcuts=sorted(win32_api.MENU_SHORTCUTS),
    )


# ---------------------------------------------------------------------------
# Vision feedback (spec 4.5) -- these work on any platform given an image file
# ---------------------------------------------------------------------------


@tool_result
def evaluate_screenshot(
    image_path: str,
    *,
    shot_type: str = "full_body",
    backend: str = "mediapipe",
) -> dict:
    """Numerically evaluate a rendered frame: cropping, centring, headroom, light.

    Deliberately platform-independent -- it only needs an image.  The numbers
    come first so the Vision-LLM only has to judge the subjective half
    (composition intent, expression, mood) rather than re-deriving geometry it
    is bad at.
    """

    resolved = resolve_input_path(image_path)
    evaluation = vision.evaluate_pose(str(resolved), backend=backend, shot_type=shot_type)
    payload = evaluation.to_dict()
    payload["suggestions"] = evaluation.suggestions()
    payload["llm_prompt"] = vision.build_vision_llm_prompt(evaluation)
    if not evaluation.detected:
        payload["hint"] = (
            "No skeleton detected. Install the [vision] extra "
            "(pip install 'mmd-mcp-server[vision]') for MediaPipe, or judge the frame "
            "with a Vision-LLM using llm_prompt."
        )
    return ok(**payload)


@tool_result
def vision_feedback_prompt(
    image_path: str,
    *,
    intent: str = "",
    llm_response: dict | None = None,
    shot_type: str = "full_body",
) -> dict:
    """Merge numeric measurements with a Vision-LLM verdict into concrete fixes.

    Call once to get ``llm_prompt``, show the image plus that prompt to a
    Vision-LLM, then call again with ``llm_response=`` to get the merged plan.
    Numeric findings win on conflict -- a measured crop is a fact, an LLM's
    impression of framing is not.
    """

    resolved = resolve_input_path(image_path)
    evaluation = vision.evaluate_pose(str(resolved), shot_type=shot_type)
    if llm_response is None:
        return ok(
            stage="awaiting_llm",
            llm_prompt=vision.build_vision_llm_prompt(evaluation, intent=intent),
            numeric=evaluation.to_dict(),
            instruction=(
                "Show the image and llm_prompt to a Vision-LLM, then re-call this tool "
                "with llm_response set to its JSON verdict."
            ),
        )
    merged = vision.merge_feedback(evaluation, llm_response=llm_response)
    return ok(stage="merged", **merged)


MMD_CONTROL_TOOLS: dict[str, Any] = {
    "mmd_status": mmd_status,
    "find_mmd_installation": find_mmd_installation,
    "launch_mmd": launch_mmd,
    "stop_mmd": stop_mmd,
    "send_mmd_command": send_mmd_command,
    "set_mmd_frame": set_mmd_frame,
    "capture_mmd_screenshot": capture_mmd_screenshot,
    "list_mmd_menus": list_mmd_menus,
    "evaluate_screenshot": evaluate_screenshot,
    "vision_feedback_prompt": vision_feedback_prompt,
}
