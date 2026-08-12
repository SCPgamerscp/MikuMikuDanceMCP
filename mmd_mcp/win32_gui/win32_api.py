"""Thin, testable wrapper over the Win32 calls we need.

Design rule: **every** Windows API touch happens inside this module and is
reachable through a small function with a plain-Python signature. That is what
makes ``tests/mocks/mock_win32.py`` able to substitute the whole GUI layer.

Input is sent with ``SendInput`` (via pywin32) rather than ``PostMessage``,
because MMD's DirectX viewport ignores posted messages for camera/viewport
interaction.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ..config import Config, get_config

# Windows message / virtual-key constants (defined locally so this module
# imports cleanly on non-Windows hosts).
WM_CLOSE = 0x0010
WM_COMMAND = 0x0111
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
SW_RESTORE = 9
SW_SHOW = 5

VK_CODES: dict[str, int] = {
    "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B,
    "space": 0x20, "tab": 0x09, "backspace": 0x08, "delete": 0x2E,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "ctrl": 0x11, "shift": 0x10, "alt": 0x12,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
    **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz"},
    **{str(d): ord(str(d)) for d in range(10)},
}


class Win32Unavailable(RuntimeError):
    """Raised when a GUI operation is attempted off-Windows or without pywin32."""


@dataclass(slots=True)
class WindowInfo:
    handle: int
    title: str
    class_name: str = ""
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    responding: bool = True
    visible: bool = True

    @property
    def width(self) -> int:
        return self.rect[2] - self.rect[0]

    @property
    def height(self) -> int:
        return self.rect[3] - self.rect[1]

    def to_dict(self) -> dict:
        return {
            "handle": self.handle,
            "title": self.title,
            "class_name": self.class_name,
            "rect": list(self.rect),
            "size": [self.width, self.height],
            "responding": self.responding,
            "visible": self.visible,
        }


# ---------------------------------------------------------------------------
# Backend plumbing (swappable for tests)
# ---------------------------------------------------------------------------

_BACKEND: Any = None


def set_backend(backend: Any) -> None:
    """Inject a fake win32gui-like backend (used by the mock test suite)."""
    global _BACKEND
    _BACKEND = backend


def _win32() -> Any:
    """Return the active backend, importing pywin32 on demand."""
    if _BACKEND is not None:
        return _BACKEND
    if sys.platform != "win32":
        raise Win32Unavailable(
            "GUI automation requires Windows. On this platform you can still use "
            "all file-based tools (VMD/PMX/PMM parsing, motion generation)."
        )
    try:
        import win32api  # type: ignore[import-not-found]
        import win32con  # type: ignore[import-not-found]
        import win32gui  # type: ignore[import-not-found]
        import win32process  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise Win32Unavailable(
            "pywin32 is not installed. Install it with: pip install 'mmd-mcp-server[win32]'"
        ) from exc

    class _RealBackend:
        gui = win32gui
        api = win32api
        con = win32con
        process = win32process

    return _RealBackend()


# ---------------------------------------------------------------------------
# Window discovery
# ---------------------------------------------------------------------------

def enumerate_windows(title_filter: str | None = None) -> list[WindowInfo]:
    """List visible top-level windows, optionally filtered by title substring."""
    backend = _win32()
    results: list[WindowInfo] = []

    def callback(handle: int, _extra: Any) -> bool:
        if not backend.gui.IsWindowVisible(handle):
            return True
        title = backend.gui.GetWindowText(handle)
        if not title:
            return True
        if title_filter and title_filter.lower() not in title.lower():
            return True
        try:
            rect = backend.gui.GetWindowRect(handle)
            class_name = backend.gui.GetClassName(handle)
        except Exception:  # pragma: no cover
            rect, class_name = (0, 0, 0, 0), ""
        results.append(
            WindowInfo(handle=handle, title=title, class_name=class_name, rect=rect)
        )
        return True

    backend.gui.EnumWindows(callback, None)
    return results


def find_mmd_window() -> WindowInfo | None:
    """Find MMD's main window, tolerating the various title variants."""
    from .process_control import MMD_WINDOW_TITLE_HINTS

    try:
        windows = enumerate_windows()
    except Win32Unavailable:
        return None

    for hint in MMD_WINDOW_TITLE_HINTS:
        for w in windows:
            if hint.lower() in w.title.lower():
                w.responding = is_responding(w.handle)
                return w
    return None


def require_mmd_window() -> WindowInfo:
    window = find_mmd_window()
    if window is None:
        raise Win32Unavailable(
            "No MikuMikuDance window found. Start MMD first "
            "(the `launch_mmd` tool can do it for you)."
        )
    return window


def is_responding(handle: int, timeout_ms: int = 1000) -> bool:
    """Ping the window's message loop."""
    backend = _win32()
    try:
        result = backend.gui.SendMessageTimeout(
            handle, 0x0000, 0, 0, 0x0002, timeout_ms  # WM_NULL, SMTO_ABORTIFHUNG
        )
        return result is not None
    except Exception:
        return False


def focus_window(handle: int) -> None:
    """Bring a window to the foreground (required before SendInput)."""
    backend = _win32()
    try:
        backend.gui.ShowWindow(handle, SW_RESTORE)
    except Exception:
        pass
    backend.gui.SetForegroundWindow(handle)
    time.sleep(0.12)  # let the WM settle before injecting input


def close_window(handle: int) -> None:
    _win32().gui.PostMessage(handle, WM_CLOSE, 0, 0)


def get_window_rect(handle: int) -> tuple[int, int, int, int]:
    return _win32().gui.GetWindowRect(handle)


# ---------------------------------------------------------------------------
# Input injection
# ---------------------------------------------------------------------------

def send_key(key: str, *, modifiers: Sequence[str] = (), hold_ms: int = 30) -> None:
    """Press a key (with optional ctrl/shift/alt) into the focused window."""
    backend = _win32()
    codes = [VK_CODES[m.lower()] for m in modifiers]
    key_code = VK_CODES.get(key.lower())
    if key_code is None:
        raise ValueError(f"Unknown key '{key}'. Known keys: {sorted(VK_CODES)[:20]}...")

    KEYEVENTF_KEYUP = 0x0002
    for code in codes:
        backend.api.keybd_event(code, 0, 0, 0)
    backend.api.keybd_event(key_code, 0, 0, 0)
    time.sleep(hold_ms / 1000.0)
    backend.api.keybd_event(key_code, 0, KEYEVENTF_KEYUP, 0)
    for code in reversed(codes):
        backend.api.keybd_event(code, 0, KEYEVENTF_KEYUP, 0)


def send_text(text: str, *, per_char_delay_ms: int = 12) -> None:
    """Type a string using WM_CHAR-compatible key events."""
    backend = _win32()
    for char in text:
        code = backend.api.VkKeyScan(char) if hasattr(backend.api, "VkKeyScan") else ord(char)
        vk = code & 0xFF
        shift = bool(code & 0x100)
        if shift:
            backend.api.keybd_event(VK_CODES["shift"], 0, 0, 0)
        backend.api.keybd_event(vk, 0, 0, 0)
        backend.api.keybd_event(vk, 0, 0x0002, 0)
        if shift:
            backend.api.keybd_event(VK_CODES["shift"], 0, 0x0002, 0)
        time.sleep(per_char_delay_ms / 1000.0)


def click(x: int, y: int, *, button: str = "left", double: bool = False) -> None:
    """Click at absolute screen coordinates."""
    backend = _win32()
    down, up = {
        "left": (0x0002, 0x0004),
        "right": (0x0008, 0x0010),
        "middle": (0x0020, 0x0040),
    }[button]

    backend.api.SetCursorPos((x, y))
    time.sleep(0.03)
    for _ in range(2 if double else 1):
        backend.api.mouse_event(down, 0, 0, 0, 0)
        time.sleep(0.02)
        backend.api.mouse_event(up, 0, 0, 0, 0)
        if double:
            time.sleep(0.05)


def drag(x1: int, y1: int, x2: int, y2: int, *, steps: int = 20, button: str = "left") -> None:
    """Smooth drag -- MMD's viewport ignores teleporting cursors."""
    backend = _win32()
    down, up = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010)}[button]

    backend.api.SetCursorPos((x1, y1))
    time.sleep(0.05)
    backend.api.mouse_event(down, 0, 0, 0, 0)
    for i in range(1, steps + 1):
        t = i / steps
        backend.api.SetCursorPos((
            int(x1 + (x2 - x1) * t),
            int(y1 + (y2 - y1) * t),
        ))
        time.sleep(0.01)
    backend.api.mouse_event(up, 0, 0, 0, 0)


def click_in_window(handle: int, rel_x: int, rel_y: int, **kwargs) -> None:
    """Click at window-relative coordinates."""
    left, top, _, _ = get_window_rect(handle)
    click(left + rel_x, top + rel_y, **kwargs)


# ---------------------------------------------------------------------------
# Menus
# ---------------------------------------------------------------------------

#: MMD menu paths -> the keyboard accelerator that reaches them.
#: Keyboard is preferred over coordinate clicking: it survives window resizing
#: and different MMD versions/locales far better than pixel offsets.
MENU_SHORTCUTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "file.open": ("o", ("ctrl",)),
    "file.save": ("s", ("ctrl",)),
    "file.save_as": ("s", ("ctrl", "shift")),
    "edit.undo": ("z", ("ctrl",)),
    "edit.redo": ("y", ("ctrl",)),
    "play.play": ("space", ()),
}


def invoke_menu(path: str, *, handle: int | None = None) -> dict:
    """Trigger a menu action by logical name (e.g. ``"file.save"``)."""
    window = handle if handle is not None else require_mmd_window().handle
    focus_window(window)

    if path in MENU_SHORTCUTS:
        key, modifiers = MENU_SHORTCUTS[path]
        send_key(key, modifiers=modifiers)
        return {"method": "accelerator", "path": path, "key": key,
                "modifiers": list(modifiers)}

    entry = find_menu_item(window, path)
    if entry is None:
        raise ValueError(
            f"Menu path '{path}' not found. Known shortcuts: {sorted(MENU_SHORTCUTS)}"
        )
    _win32().gui.PostMessage(window, WM_COMMAND, entry, 0)
    return {"method": "wm_command", "path": path, "command_id": entry}


def find_menu_item(handle: int, path: str) -> int | None:
    """Walk the real HMENU tree to resolve ``"File/Open"`` to a command id."""
    backend = _win32()
    try:
        menu = backend.gui.GetMenu(handle)
    except Exception:
        return None
    if not menu:
        return None

    parts = [p.strip().lower() for p in path.replace(".", "/").split("/") if p.strip()]
    current = menu
    for depth, part in enumerate(parts):
        count = backend.gui.GetMenuItemCount(current)
        matched = None
        for i in range(count):
            try:
                label = backend.gui.GetMenuString(current, i, 0x0400)  # MF_BYPOSITION
            except Exception:
                continue
            clean = label.replace("&", "").strip().lower()
            if clean.startswith(part) or part in clean:
                matched = i
                break
        if matched is None:
            return None
        if depth == len(parts) - 1:
            return backend.gui.GetMenuItemID(current, matched)
        current = backend.gui.GetSubMenu(current, matched)
        if not current:
            return None
    return None


def list_menus(handle: int | None = None, max_depth: int = 2) -> list[dict]:
    """Dump MMD's menu tree -- handy for an LLM discovering what's available."""
    backend = _win32()
    window = handle if handle is not None else require_mmd_window().handle
    try:
        menu = backend.gui.GetMenu(window)
    except Exception:
        return []
    if not menu:
        return []

    def walk(hmenu: int, depth: int) -> list[dict]:
        if depth > max_depth:
            return []
        items: list[dict] = []
        for i in range(backend.gui.GetMenuItemCount(hmenu)):
            try:
                label = backend.gui.GetMenuString(hmenu, i, 0x0400)
            except Exception:
                continue
            sub = backend.gui.GetSubMenu(hmenu, i)
            entry: dict = {"label": label.replace("&", "").strip()}
            if sub:
                entry["children"] = walk(sub, depth + 1)
            else:
                entry["command_id"] = backend.gui.GetMenuItemID(hmenu, i)
            items.append(entry)
        return items

    return walk(menu, 0)


# ---------------------------------------------------------------------------
# Timeline / playback helpers
# ---------------------------------------------------------------------------

def set_frame(frame: int, *, handle: int | None = None) -> dict:
    """Move MMD's timeline to *frame* via the frame-number spin box."""
    window = handle if handle is not None else require_mmd_window().handle
    focus_window(window)
    # The frame field sits at a stable offset in MMD's fixed-layout toolbar.
    click_in_window(window, 63, 92, double=True)
    send_key("a", modifiers=("ctrl",))
    send_text(str(int(frame)))
    send_key("enter")
    return {"frame": int(frame), "window": window}


def play(handle: int | None = None) -> dict:
    invoke_menu("play.play", handle=handle)
    return {"playing": True}


def screenshot_window(
    handle: int | None = None,
    output_path: str | None = None,
    config: Config | None = None,
) -> str:
    """Capture the MMD window to a PNG inside the sandbox."""
    from pathlib import Path

    from ..security import ensure_writable

    cfg = config or get_config()
    window = handle if handle is not None else require_mmd_window().handle
    rect = get_window_rect(window)

    if output_path is None:
        target_dir = cfg.vision.screenshot_dir or (cfg.workspace.root / ".cache" / "screenshots")
        output_path = str(Path(target_dir) / f"mmd_{int(time.time() * 1000)}.png")
    target = ensure_writable(output_path, cfg)

    try:
        from PIL import ImageGrab  # type: ignore[import-not-found]
    except ImportError as exc:
        raise Win32Unavailable(
            "Pillow is required for screenshots: pip install 'mmd-mcp-server[vision]'"
        ) from exc

    focus_window(window)
    time.sleep(0.2)
    image = ImageGrab.grab(bbox=rect)
    image.save(target)
    return str(target)


def safe_call(fn: Callable[..., Any], *args, **kwargs) -> dict:
    """Run a GUI call, converting platform failures into a structured result."""
    try:
        return {"ok": True, "result": fn(*args, **kwargs)}
    except Win32Unavailable as exc:
        return {"ok": False, "error": "win32_unavailable", "message": str(exc)}
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "error": type(exc).__name__, "message": str(exc)}
