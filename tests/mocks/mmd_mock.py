"""A fake MikuMikuDance + fake pywin32, good enough to drive the GUI layer.

Two things are simulated:

``MockWin32Backend``
    Exposes the ``.gui`` / ``.api`` / ``.con`` / ``.process`` attribute shape that
    :mod:`mmd_mcp.win32_gui.win32_api` expects from pywin32, backed by a
    ``MockMMD`` state object.  Every injected keystroke, click and menu command is
    recorded so tests can assert on *what the automation actually did* rather
    than on its return value.

``mock_pose_backend``
    A stand-in for MediaPipe: returns landmark dictionaries describing a
    deliberately good / cropped / off-centre subject.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mmd_mcp.win32_gui.vision import Landmark


# ---------------------------------------------------------------------------
# Fake MMD application state
# ---------------------------------------------------------------------------


@dataclass
class MockMMD:
    """Observable state of a pretend MMD instance."""

    handle: int = 0x1234
    title: str = "MikuMikuDance ver9.32 x64"
    class_name: str = "Polygon Movie Maker"
    rect: tuple[int, int, int, int] = (0, 0, 1280, 800)
    visible: bool = True
    responding: bool = True
    frame: int = 0
    playing: bool = False

    keys: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    #: (x, y, button).  There is deliberately no "was a double click" field:
    #: Windows has no such event.  A double click is two down/up pairs in quick
    #: succession, so it is recorded as two entries -- exactly what real MMD
    #: sees -- and a test must assert on that rather than on a flag the API
    #: layer could never have observed.
    clicks: list[tuple[int, int, str]] = field(default_factory=list)
    drags: list[tuple[int, int, int, int]] = field(default_factory=list)
    commands: list[int] = field(default_factory=list)
    focused: list[int] = field(default_factory=list)
    cursor: tuple[int, int] = (0, 0)

    #: label -> (submenu items | command id).  Mirrors MMD's real top menu.
    menus: dict[str, Any] = field(
        default_factory=lambda: {
            "File": {"Open": 101, "Save": 102, "Save As": 103},
            "Edit": {"Undo": 201, "Redo": 202},
            "View": {"Follow Model": 301},
        }
    )

    def reset(self) -> None:
        self.keys.clear()
        self.text.clear()
        self.clicks.clear()
        self.drags.clear()
        self.commands.clear()
        self.focused.clear()


# ---------------------------------------------------------------------------
# Fake pywin32
# ---------------------------------------------------------------------------

# Menu handles are encoded so the walker can navigate without real HMENUs:
#   0x100        -> the top-level menu bar
#   0x200 + i    -> submenu i of the menu bar
_ROOT_MENU = 0x100
_SUB_BASE = 0x200


class _MockGui:
    def __init__(self, app: MockMMD) -> None:
        self.app = app

    # --- window enumeration -------------------------------------------------
    def EnumWindows(self, callback, extra):  # noqa: N802 - pywin32 naming
        # A realistic desktop has other windows; the finder must pick MMD out.
        for handle in (0x1, self.app.handle, 0x9999):
            if callback(handle, extra) is False:
                break

    def IsWindowVisible(self, handle):  # noqa: N802
        if handle == self.app.handle:
            return self.app.visible
        return True

    def GetWindowText(self, handle):  # noqa: N802
        if handle == self.app.handle:
            return self.app.title
        return {0x1: "Program Manager", 0x9999: "Notepad"}.get(handle, "")

    def GetClassName(self, handle):  # noqa: N802
        return self.app.class_name if handle == self.app.handle else "Other"

    def GetWindowRect(self, handle):  # noqa: N802
        return self.app.rect if handle == self.app.handle else (0, 0, 100, 100)

    def SendMessageTimeout(self, handle, msg, wparam, lparam, flags, timeout):  # noqa: N802
        return 0 if self.app.responding else None

    def ShowWindow(self, handle, cmd):  # noqa: N802
        self.app.visible = True

    def SetForegroundWindow(self, handle):  # noqa: N802
        self.app.focused.append(handle)

    def PostMessage(self, handle, msg, wparam, lparam):  # noqa: N802
        # WM_COMMAND carries the menu command id.
        self.app.commands.append(wparam)

    # --- menus --------------------------------------------------------------
    def GetMenu(self, handle):  # noqa: N802
        return _ROOT_MENU if handle == self.app.handle else 0

    def GetMenuItemCount(self, hmenu):  # noqa: N802
        if hmenu == _ROOT_MENU:
            return len(self.app.menus)
        index = hmenu - _SUB_BASE
        labels = list(self.app.menus)
        if 0 <= index < len(labels):
            return len(self.app.menus[labels[index]])
        return 0

    def GetMenuString(self, hmenu, position, flags):  # noqa: N802
        if hmenu == _ROOT_MENU:
            return list(self.app.menus)[position]
        index = hmenu - _SUB_BASE
        labels = list(self.app.menus)
        return list(self.app.menus[labels[index]])[position]

    def GetSubMenu(self, hmenu, position):  # noqa: N802
        # Only the menu bar has children in this fake.
        return (_SUB_BASE + position) if hmenu == _ROOT_MENU else 0

    def GetMenuItemID(self, hmenu, position):  # noqa: N802
        if hmenu == _ROOT_MENU:
            return 0
        index = hmenu - _SUB_BASE
        labels = list(self.app.menus)
        submenu = self.app.menus[labels[index]]
        return list(submenu.values())[position]


class _MockApi:
    """Fake win32api: records injected input instead of moving the real mouse."""

    def __init__(self, app: MockMMD) -> None:
        self.app = app
        self._pressed: list[int] = []
        self._button_down = False

    def keybd_event(self, code, scan, flags, extra):  # noqa: N803
        if flags & 0x0002:  # KEYEVENTF_KEYUP
            if code in self._pressed:
                self._pressed.remove(code)
            self.app.keys.append(f"up:{code}")
        else:
            self._pressed.append(code)
            self.app.keys.append(f"down:{code}")

    def VkKeyScan(self, char):  # noqa: N802
        return ord(char.upper())

    def SetCursorPos(self, pos):  # noqa: N802
        self.app.cursor = tuple(pos)

    #: mouse_event flag -> (button name, is_press)
    _BUTTONS = {
        0x0002: ("left", True), 0x0004: ("left", False),
        0x0008: ("right", True), 0x0010: ("right", False),
        0x0020: ("middle", True), 0x0040: ("middle", False),
    }

    def mouse_event(self, flags, dx, dy, data, extra):
        x, y = self.app.cursor
        button, pressed = self._BUTTONS.get(flags, ("unknown", False))
        if pressed:
            self._button_down = True
            self._drag_start = (x, y)
        else:
            if self._button_down and getattr(self, "_drag_start", (x, y)) != (x, y):
                sx, sy = self._drag_start
                self.app.drags.append((sx, sy, x, y))
            else:
                self.app.clicks.append((x, y, button))
            self._button_down = False


class _MockCon:
    """The handful of win32con constants the layer touches."""

    SW_RESTORE = 9
    WM_CLOSE = 0x0010
    WM_COMMAND = 0x0111


class _MockProcess:
    def GetWindowThreadProcessId(self, handle):  # noqa: N802
        return (0, 4242)


class MockWin32Backend:
    """The object handed to :func:`mmd_mcp.win32_gui.win32_api.set_backend`."""

    def __init__(self, app: MockMMD | None = None) -> None:
        self.app = app or MockMMD()
        self.gui = _MockGui(self.app)
        self.api = _MockApi(self.app)
        self.con = _MockCon()
        self.process = _MockProcess()


def install_mock_backend(app: MockMMD | None = None) -> MockWin32Backend:
    """Swap the win32 layer over to the mock and return the backend."""
    from mmd_mcp.win32_gui import win32_api

    backend = MockWin32Backend(app)
    win32_api.set_backend(backend)
    return backend


# ---------------------------------------------------------------------------
# Fake pose estimation
# ---------------------------------------------------------------------------

#: Normalized (x, y) for a well-framed full-body subject.
_GOOD_POSE: dict[str, tuple[float, float]] = {
    "nose": (0.50, 0.14),
    "left_eye": (0.48, 0.13),
    "right_eye": (0.52, 0.13),
    "left_shoulder": (0.44, 0.26),
    "right_shoulder": (0.56, 0.26),
    "left_elbow": (0.41, 0.40),
    "right_elbow": (0.59, 0.40),
    "left_wrist": (0.39, 0.53),
    "right_wrist": (0.61, 0.53),
    "left_hip": (0.46, 0.55),
    "right_hip": (0.54, 0.55),
    "left_knee": (0.45, 0.72),
    "right_knee": (0.55, 0.72),
    "left_ankle": (0.45, 0.90),
    "right_ankle": (0.55, 0.90),
    "left_foot": (0.45, 0.94),
    "right_foot": (0.55, 0.94),
}


def mock_pose_backend(variant: str = "good"):
    """Return a callable suitable for ``vision.set_pose_backend``.

    variants
    --------
    ``good``      well framed, centred, feet in frame
    ``cropped``   ankles and feet below the bottom edge
    ``offcentre`` whole subject shifted hard to the right
    ``none``      nothing detected (model off-screen or hidden by an effect)
    """

    def backend(image_path: str):
        if variant == "none":
            return {}, "mock"

        landmarks: dict[str, Landmark] = {}
        for name, (x, y) in _GOOD_POSE.items():
            if variant == "cropped" and name in (
                "left_ankle", "right_ankle", "left_foot", "right_foot",
            ):
                y = 1.08
            if variant == "offcentre":
                x += 0.3
            landmarks[name] = Landmark(name=name, x=x, y=y, visibility=0.95)
        return landmarks, "mock"

    return backend
