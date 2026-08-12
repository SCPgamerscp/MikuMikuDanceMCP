"""Mock-driven tests for the Win32/GUI/vision layer.

MikuMikuDance only runs on Windows, but the automation layer that drives it is
the riskiest code in the project: it synthesises keystrokes and mouse clicks
into whatever window happens to be focused. Testing it exclusively on a Windows
box with MMD installed would mean it is effectively never tested, so the layer
is written against a small injectable backend and this suite substitutes a fake
pywin32 plus a fake MMD.

What is actually being verified here:

*   **The right window is targeted.** A fake desktop contains other windows;
    picking the wrong one means typing into the user's text editor.
*   **The correct input was injected**, asserted from the recorded keystrokes
    and clicks rather than from a return value -- a function that returns
    ``{"ok": true}`` while sending nothing would pass a weaker test.
*   **Off-Windows the tools degrade, never crash.** The whole ``mmd_control``
    tier must answer clearly on Linux, because that is where an LLM will often
    be running.
*   **Vision measurements never become invented advice.** Spec 4.5 feeds these
    numbers into an auto-tune loop, so a metric that was never measured must
    produce silence, not a confident camera correction.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from mmd_mcp.mcp_tools import mmd_control_tools as M
from mmd_mcp.win32_gui import is_supported, process_control, vision, win32_api
from mmd_mcp.win32_gui.win32_api import VK_CODES, Win32Unavailable, WindowInfo

from tests.mocks.mmd_mock import MockMMD, install_mock_backend, mock_pose_backend


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mmd() -> MockMMD:
    """A fake MMD with the win32 layer pointed at it, torn down afterwards.

    The backend is a module-level global, so leaving it installed would let a
    GUI test silently satisfy a later test that was supposed to prove the
    off-Windows degradation path.
    """

    app = MockMMD()
    install_mock_backend(app)
    yield app
    win32_api.set_backend(None)


@pytest.fixture
def pose():
    """Install a fake pose estimator; restore the real one afterwards."""

    def _install(variant: str = "good"):
        vision.set_pose_backend(mock_pose_backend(variant))
        return variant

    yield _install
    vision.set_pose_backend(None)


@pytest.fixture
def grey_png(workspace) -> Path:
    """A real, decodable image inside the sandbox (mid-grey, so not 'dark')."""

    path = Path(workspace.workspace.root) / "frame.png"
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow is a test dependency here
        pytest.skip("Pillow is required for image-based vision tests")
    Image.new("RGB", (64, 64), (128, 128, 128)).save(path)
    return path


# ---------------------------------------------------------------------------
# Backend injection -- the seam the whole suite depends on
# ---------------------------------------------------------------------------


class TestBackendSeam:
    def test_without_a_backend_the_layer_refuses_rather_than_importing_pywin32(self):
        """On Linux every GUI entry point must raise Win32Unavailable.

        Not ImportError, and not a segfault from calling into a missing DLL: a
        named exception the tool layer already knows how to turn into a helpful
        message.
        """

        win32_api.set_backend(None)
        if sys.platform == "win32":  # pragma: no cover - CI is Linux
            pytest.skip("this asserts the non-Windows path")
        with pytest.raises(Win32Unavailable):
            win32_api.enumerate_windows()

    def test_the_unavailable_message_says_what_still_works(self):
        """A dead end is worse than a detour; the message must offer the detour."""

        win32_api.set_backend(None)
        if sys.platform == "win32":  # pragma: no cover
            pytest.skip("this asserts the non-Windows path")
        with pytest.raises(Win32Unavailable) as exc:
            win32_api.enumerate_windows()
        message = str(exc.value).lower()
        assert "windows" in message
        assert "vmd" in message or "file-based" in message

    def test_installing_a_backend_makes_the_layer_operate_on_the_fake(self, mmd):
        assert win32_api.enumerate_windows()

    def test_the_backend_is_torn_down_between_tests(self):
        """Guards the fixture itself: a leaked backend would fake later results."""

        assert win32_api._BACKEND is None


# ---------------------------------------------------------------------------
# Window discovery
# ---------------------------------------------------------------------------


class TestWindowDiscovery:
    def test_mmd_is_picked_out_of_a_desktop_containing_other_windows(self, mmd):
        """Targeting the wrong window means typing into the user's other apps."""

        window = win32_api.find_mmd_window()
        assert window is not None
        assert window.handle == mmd.handle
        assert "MikuMikuDance" in window.title

    def test_windows_without_a_title_are_skipped(self, mmd):
        """Untitled windows are tool windows and message sinks, never MMD."""

        titles = [w.title for w in win32_api.enumerate_windows()]
        assert "" not in titles

    def test_an_invisible_mmd_is_not_reported(self, mmd):
        """A minimised-to-nothing or still-initialising window cannot take input."""

        mmd.visible = False
        assert win32_api.find_mmd_window() is None

    def test_the_title_filter_narrows_the_enumeration(self, mmd):
        assert len(win32_api.enumerate_windows("notepad")) == 1
        assert len(win32_api.enumerate_windows("mikumikudance")) == 1
        assert win32_api.enumerate_windows("nonexistent_app") == []

    def test_the_filter_is_case_insensitive(self, mmd):
        """Window titles vary by MMD build and locale; casing must not matter."""

        assert win32_api.enumerate_windows("MIKUMIKUDANCE")
        assert win32_api.enumerate_windows("mikumikudance")

    @pytest.mark.parametrize(
        "title",
        [
            "MikuMikuDance ver9.32 x64",
            "MikuMikuDance ver9.31",
            "MMD",
            "MikuMikuDanceE ver9.26",
            "[project.pmm] - MikuMikuDance",
        ],
    )
    def test_every_realistic_title_variant_is_recognised(self, mmd, title):
        """Users run many MMD builds; the finder must not hardcode one string."""

        mmd.title = title
        assert win32_api.find_mmd_window() is not None

    def test_a_hung_window_is_found_but_flagged_not_responding(self, mmd):
        """Reporting "not found" for a busy MMD would trigger a pointless relaunch."""

        mmd.responding = False
        window = win32_api.find_mmd_window()
        assert window is not None
        assert window.responding is False

    def test_require_mmd_window_explains_how_to_fix_the_absence(self, mmd):
        mmd.visible = False
        with pytest.raises(Win32Unavailable) as exc:
            win32_api.require_mmd_window()
        assert "launch_mmd" in str(exc.value)

    def test_window_geometry_is_derived_not_stored_twice(self):
        """width/height must follow rect, or a resize desynchronises them."""

        info = WindowInfo(handle=1, title="t", rect=(10, 20, 1290, 740))
        assert info.width == 1280
        assert info.height == 720
        assert info.to_dict()["size"] == [1280, 720]

    def test_window_info_is_json_safe(self, mmd):
        import json

        json.dumps(win32_api.find_mmd_window().to_dict())


# ---------------------------------------------------------------------------
# Input injection
# ---------------------------------------------------------------------------


class TestKeyboardInput:
    def test_a_key_is_pressed_and_released(self, mmd):
        """A key left held down would corrupt every subsequent keystroke."""

        win32_api.send_key("a")
        assert mmd.keys == [f"down:{VK_CODES['a']}", f"up:{VK_CODES['a']}"]

    def test_modifiers_wrap_the_key_and_release_in_reverse_order(self, mmd):
        """Ctrl+Shift+S: releasing ctrl before shift can leave shift latched."""

        win32_api.send_key("s", modifiers=("ctrl", "shift"))
        ctrl, shift, s = VK_CODES["ctrl"], VK_CODES["shift"], VK_CODES["s"]
        assert mmd.keys == [
            f"down:{ctrl}", f"down:{shift}", f"down:{s}",
            f"up:{s}", f"up:{shift}", f"up:{ctrl}",
        ]

    def test_no_key_is_left_pressed_after_a_chord(self, mmd):
        """Asserted against the fake's own press tracking, not the log."""

        win32_api.send_key("z", modifiers=("ctrl",))
        backend = win32_api._BACKEND
        assert backend.api._pressed == []

    def test_an_unknown_key_names_some_valid_ones(self, mmd):
        with pytest.raises(ValueError) as exc:
            win32_api.send_key("ctrl+alt+banana")
        assert "Unknown key" in str(exc.value)

    def test_key_names_are_case_insensitive(self, mmd):
        win32_api.send_key("S")
        assert mmd.keys[0] == f"down:{VK_CODES['s']}"

    def test_modifier_names_are_case_insensitive(self, mmd):
        win32_api.send_key("s", modifiers=("CTRL",))
        assert mmd.keys[0] == f"down:{VK_CODES['ctrl']}"

    @pytest.mark.parametrize("key", ["enter", "esc", "space", "tab", "f1", "f12", "left", "0", "9"])
    def test_the_keys_mmd_automation_actually_needs_are_all_mapped(self, mmd, key):
        win32_api.send_key(key)
        assert mmd.keys

    def test_function_keys_map_to_the_real_vk_range(self):
        """F1..F12 are 0x70..0x7B; an off-by-one here silently hits numpad keys."""

        assert VK_CODES["f1"] == 0x70
        assert VK_CODES["f12"] == 0x7B

    def test_typing_text_emits_a_press_and_release_per_character(self, mmd):
        win32_api.send_text("120", per_char_delay_ms=0)
        assert len(mmd.keys) == 6

    def test_typing_an_empty_string_sends_nothing(self, mmd):
        win32_api.send_text("", per_char_delay_ms=0)
        assert mmd.keys == []


class TestMouseInput:
    def test_a_click_lands_at_the_requested_coordinates(self, mmd):
        win32_api.click(400, 300)
        assert mmd.clicks == [(400, 300, "left")]

    def test_a_double_click_is_two_clicks_at_the_same_point(self, mmd):
        """Windows has no double-click event, so it must really be sent twice.

        Asserted as two recorded presses rather than as a flag, because a flag
        is something the API layer sets and could therefore report without ever
        injecting the second press.
        """

        win32_api.click(400, 300, double=True)
        assert mmd.clicks == [(400, 300, "left"), (400, 300, "left")]

    @pytest.mark.parametrize("button", ["left", "right", "middle"])
    def test_the_requested_button_is_the_one_pressed(self, mmd, button):
        """Right-click opens MMD's context menu; sending left would do nothing."""

        win32_api.click(10, 20, button=button)
        assert mmd.clicks == [(10, 20, button)]

    def test_an_unknown_button_is_rejected_rather_than_defaulted(self, mmd):
        """Silently substituting "left" for a typo'd button would be worse."""

        with pytest.raises(KeyError):
            win32_api.click(1, 1, button="scroll_wheel_sideways")

    def test_a_drag_moves_through_intermediate_points(self, mmd):
        """MMD's viewport ignores a teleporting cursor, so steps are load-bearing.

        The drag must also be recorded as a drag rather than as a click at the
        destination, which is what a zero-step implementation would produce.
        """

        win32_api.drag(100, 100, 300, 200, steps=10)
        assert mmd.drags == [(100, 100, 300, 200)]
        assert mmd.clicks == []

    def test_a_drag_ends_exactly_on_the_target(self, mmd):
        """Integer step rounding must not leave the cursor short of the target."""

        win32_api.drag(0, 0, 97, 53, steps=7)
        assert mmd.cursor == (97, 53)

    def test_window_relative_clicks_are_offset_by_the_window_origin(self, mmd):
        """MMD is rarely at 0,0; using screen coords directly clicks the desktop."""

        mmd.rect = (500, 250, 1780, 1050)
        win32_api.click_in_window(mmd.handle, 63, 92)
        assert mmd.clicks == [(563, 342, "left")]


# ---------------------------------------------------------------------------
# Menus
# ---------------------------------------------------------------------------


class TestMenus:
    def test_a_known_action_uses_the_keyboard_accelerator(self, mmd):
        """Accelerators survive window resizing and locale changes; pixels do not."""

        result = win32_api.invoke_menu("file.save")
        assert result["method"] == "accelerator"
        assert result["key"] == "s"
        assert result["modifiers"] == ["ctrl"]
        assert mmd.keys == [
            f"down:{VK_CODES['ctrl']}", f"down:{VK_CODES['s']}",
            f"up:{VK_CODES['s']}", f"up:{VK_CODES['ctrl']}",
        ]

    def test_the_window_is_focused_before_input_is_injected(self, mmd):
        """SendInput goes to the *foreground* window, whichever one that is.

        Without the focus call the keystrokes land wherever the user was last
        typing -- this is the difference between saving a .pmm and inserting
        "ctrl+s" into someone's document.
        """

        win32_api.invoke_menu("file.save")
        assert mmd.focused == [mmd.handle]

    def test_an_action_without_an_accelerator_falls_back_to_wm_command(self, mmd):
        """MMD exposes far more menu items than it has shortcuts for."""

        result = win32_api.invoke_menu("View/Follow Model")
        assert result["method"] == "wm_command"
        assert result["command_id"] == 301
        assert mmd.commands == [301]

    def test_the_real_menu_tree_resolves_a_path_to_a_command_id(self, mmd):
        assert win32_api.find_menu_item(mmd.handle, "File/Open") == 101
        assert win32_api.find_menu_item(mmd.handle, "Edit/Redo") == 202

    def test_dots_and_slashes_are_interchangeable_in_a_menu_path(self, mmd):
        """The LLM sees "file.save" in the shortcut table and "File/Save" in menus."""

        assert win32_api.find_menu_item(mmd.handle, "file.save") == 102
        assert win32_api.find_menu_item(mmd.handle, "File/Save") == 102

    def test_menu_lookup_ignores_the_ampersand_accelerator_marker(self, mmd):
        """Real MMD labels are "&File" / "&Open"; matching must not see the &."""

        mmd.menus = {"&File": {"&Open": 101, "Save &As": 103}}
        assert win32_api.find_menu_item(mmd.handle, "File/Open") == 101
        assert win32_api.find_menu_item(mmd.handle, "File/Save As") == 103

    def test_an_unknown_menu_path_resolves_to_none_rather_than_a_wrong_id(self, mmd):
        """Returning a neighbouring id would fire an unrelated menu command."""

        assert win32_api.find_menu_item(mmd.handle, "File/Nonexistent") is None
        assert win32_api.find_menu_item(mmd.handle, "Nonexistent/Open") is None

    def test_an_unresolvable_action_raises_and_lists_the_known_shortcuts(self, mmd):
        with pytest.raises(ValueError) as exc:
            win32_api.invoke_menu("file.export_to_blender")
        assert "file.save" in str(exc.value)

    def test_a_window_with_no_menu_bar_yields_an_empty_tree(self, mmd):
        """A dialog is focused, not the main window -- report nothing, not a crash."""

        assert win32_api.find_menu_item(0xDEAD, "File/Open") is None
        assert win32_api.list_menus(0xDEAD) == []

    def test_the_menu_tree_is_dumped_for_llm_discovery(self, mmd):
        """Menu layout differs per MMD version, so the LLM must be able to look."""

        menus = win32_api.list_menus(mmd.handle)
        labels = [m["label"] for m in menus]
        assert labels == ["File", "Edit", "View"]
        children = {c["label"]: c["command_id"] for c in menus[0]["children"]}
        assert children == {"Open": 101, "Save": 102, "Save As": 103}

    def test_depth_limiting_stops_the_walk(self, mmd):
        """MMD's menus are shallow; an unbounded walk risks a cyclic HMENU."""

        menus = win32_api.list_menus(mmd.handle, max_depth=0)
        assert menus
        assert all("children" not in m or m["children"] == [] for m in menus)

    def test_every_advertised_shortcut_is_a_sendable_key(self, mmd):
        """A shortcut table entry that send_key rejects is a latent crash."""

        for path, (key, modifiers) in win32_api.MENU_SHORTCUTS.items():
            assert key.lower() in VK_CODES, f"{path} uses unsendable key {key!r}"
            for mod in modifiers:
                assert mod.lower() in VK_CODES, f"{path} uses unknown modifier {mod!r}"


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------


class TestTimeline:
    def test_setting_a_frame_selects_the_field_then_overwrites_it(self, mmd):
        """Without select-all the digits append: frame 30 becomes frame 030 or 3030."""

        win32_api.set_frame(120)
        assert mmd.clicks, "the frame field was never clicked"
        ctrl, a = VK_CODES["ctrl"], VK_CODES["a"]
        assert f"down:{ctrl}" in mmd.keys and f"down:{a}" in mmd.keys
        digits = [f"down:{ord(c)}" for c in "120"]
        assert all(d in mmd.keys for d in digits)
        assert mmd.keys[-2] == f"down:{VK_CODES['enter']}"

    def test_the_frame_field_is_double_clicked_to_select_its_contents(self, mmd):
        """Two presses at one point, so the existing frame number is replaced."""

        win32_api.set_frame(1)
        assert len(mmd.clicks) == 2
        assert mmd.clicks[0] == mmd.clicks[1]

    def test_a_float_frame_is_coerced_to_an_int_not_typed_as_a_decimal(self, mmd):
        """MMD's frame box rejects "120.0" outright."""

        win32_api.set_frame(120.0)
        assert f"down:{ord('.')}" not in mmd.keys

    def test_play_uses_the_spacebar(self, mmd):
        assert win32_api.play()["playing"] is True
        assert f"down:{VK_CODES['space']}" in mmd.keys


# ---------------------------------------------------------------------------
# safe_call
# ---------------------------------------------------------------------------


class TestSafeCall:
    def test_a_success_is_wrapped_with_its_return_value(self, mmd):
        result = win32_api.safe_call(win32_api.find_mmd_window)
        assert result["ok"] is True
        assert result["result"].handle == mmd.handle

    def test_an_unavailable_platform_becomes_a_structured_result(self):
        win32_api.set_backend(None)
        if sys.platform == "win32":  # pragma: no cover
            pytest.skip("this asserts the non-Windows path")
        result = win32_api.safe_call(win32_api.enumerate_windows)
        assert result["ok"] is False
        assert result["error"] == "win32_unavailable"
        assert result["message"]

    def test_an_unexpected_error_is_named_rather_than_leaked(self, mmd):
        """The LLM gets a type name it can reason about instead of a traceback."""

        def explode():
            raise RuntimeError("the GUI fell over")

        result = win32_api.safe_call(explode)
        assert result == {
            "ok": False, "error": "RuntimeError", "message": "the GUI fell over",
        }


# ---------------------------------------------------------------------------
# Process control
# ---------------------------------------------------------------------------


class TestProcessControl:
    def test_off_windows_the_status_is_honest_about_being_unavailable(self, workspace):
        if sys.platform == "win32":  # pragma: no cover
            pytest.skip("this asserts the non-Windows path")
        info = process_control.get_status(workspace)
        assert info.running is False
        assert info.notes, "silence would look like 'MMD is simply not running'"
        assert any("windows" in n.lower() for n in info.notes)

    def test_the_status_note_points_at_what_does_work(self, workspace):
        if sys.platform == "win32":  # pragma: no cover
            pytest.skip("this asserts the non-Windows path")
        note = " ".join(process_control.get_status(workspace).notes).lower()
        assert "vmd" in note or "file-based" in note

    def test_discovery_finds_a_configured_executable(self, workspace, tmp_path):
        """The config value outranks every search heuristic."""

        exe = tmp_path / "MikuMikuDance.exe"
        exe.write_bytes(b"MZ")
        workspace.mmd.exe_path = str(exe)
        assert process_control.discover_mmd(workspace) == [exe]

    def test_a_configured_path_that_does_not_exist_is_ignored(self, workspace):
        """A stale config entry must not shadow a real installation."""

        workspace.mmd.exe_path = "/nonexistent/MikuMikuDance.exe"
        assert process_control.discover_mmd(workspace) == []

    def test_a_bounded_scan_finds_the_executable_in_a_search_root(self, workspace, tmp_path):
        root = tmp_path / "Programs"
        nested = root / "MikuMikuDance_v932x64"
        nested.mkdir(parents=True)
        (nested / "MikuMikuDance.exe").write_bytes(b"MZ")
        workspace.mmd.search_roots = [root]
        assert process_control.discover_mmd(workspace) == [nested / "MikuMikuDance.exe"]

    def test_the_scan_is_depth_limited(self, workspace, tmp_path):
        """An unbounded walk of C:\\ takes minutes -- a terrible first run."""

        deep = tmp_path / "a" / "b" / "c" / "d" / "e" / "f"
        deep.mkdir(parents=True)
        (deep / "MikuMikuDance.exe").write_bytes(b"MZ")
        workspace.mmd.search_roots = [tmp_path]
        assert process_control.discover_mmd(workspace) == []

    @pytest.mark.parametrize("name", ["MikuMikuDance.exe", "MMD.exe", "MikuMikuDanceE.exe"])
    def test_the_known_executable_names_are_all_discoverable(self, workspace, tmp_path, name):
        """The English build and renamed copies are both common in the wild."""

        folder = tmp_path / f"dir_{name}"
        folder.mkdir()
        (folder / name).write_bytes(b"MZ")
        workspace.mmd.search_roots = [folder]
        assert process_control.discover_mmd(workspace) == [folder / name]

    def test_duplicate_hits_are_collapsed(self, workspace, tmp_path):
        """The same exe found by config and by scan must be listed once."""

        folder = tmp_path / "MMD"
        folder.mkdir()
        exe = folder / "MikuMikuDance.exe"
        exe.write_bytes(b"MZ")
        workspace.mmd.exe_path = str(exe)
        workspace.mmd.search_roots = [folder]
        assert process_control.discover_mmd(workspace) == [exe]

    def test_a_nonexistent_search_root_is_skipped_quietly(self, workspace, tmp_path):
        """Config files outlive the drives they mention."""

        workspace.mmd.search_roots = [tmp_path / "nope", Path("/definitely/not/here")]
        assert process_control.discover_mmd(workspace) == []

    def test_a_file_given_as_a_search_root_does_not_crash_the_scan(self, workspace, tmp_path):
        not_a_dir = tmp_path / "roots.txt"
        not_a_dir.write_text("oops")
        workspace.mmd.search_roots = [not_a_dir]
        assert process_control.discover_mmd(workspace) == []

    def test_failing_to_find_mmd_explains_every_place_it_looked(self, workspace):
        """"Not found" without the search list is unactionable."""

        with pytest.raises(process_control.MMDNotFoundError) as exc:
            process_control.resolve_mmd_path(workspace)
        message = str(exc.value)
        assert "exe_path" in message
        assert "mmd-mcp setup" in message

    def test_stopping_a_process_that_is_not_running_is_not_an_error(self, workspace):
        """Idempotent shutdown: nothing to close is a success, not a failure."""

        result = process_control.stop_mmd(workspace)
        assert result["stopped"] is False
        assert "not running" in result["reason"]

    def test_stopping_a_dead_process_never_reaches_the_approval_gate(self, workspace):
        """Asking the user to confirm closing nothing is approval fatigue."""

        from mmd_mcp.security import get_approval_manager

        process_control.stop_mmd(workspace)
        assert get_approval_manager().pending() == []

    def test_the_watchdog_reports_unhealthy_and_recommends_a_launch(self, workspace):
        report = process_control.watchdog_check(workspace)
        assert report["healthy"] is False
        assert report["recommended_action"] == "launch"
        assert report["problems"]

    def test_the_watchdog_payload_is_json_safe(self, workspace):
        import json

        json.dumps(process_control.watchdog_check(workspace))

    def test_ffmpeg_is_located_from_the_path(self, workspace):
        """Needed by the render pipeline; absence must be None, not a raise."""

        found = process_control.find_ffmpeg(workspace)
        assert found is None or found.exists()

    def test_a_configured_ffmpeg_that_is_missing_falls_back_to_the_path(self, workspace):
        workspace.render.ffmpeg_path = "/nonexistent/ffmpeg"
        found = process_control.find_ffmpeg(workspace)
        assert found is None or found.name.startswith("ffmpeg")

    def test_launching_off_windows_fails_before_spawning_anything(self, workspace, tmp_path):
        """The guard must come before Popen, or we exec a Windows binary on Linux."""

        if sys.platform == "win32":  # pragma: no cover
            pytest.skip("this asserts the non-Windows path")
        exe = tmp_path / "MikuMikuDance.exe"
        exe.write_bytes(b"MZ")
        workspace.mmd.exe_path = str(exe)
        workspace.approval.enabled = False
        with pytest.raises(RuntimeError):
            process_control.launch_mmd(workspace)

    def test_launching_asks_for_approval_before_anything_else(self, workspace, tmp_path):
        """Spec 5: launching a process is one of the gated operations."""

        from mmd_mcp.security import ApprovalRequired

        exe = tmp_path / "MikuMikuDance.exe"
        exe.write_bytes(b"MZ")
        workspace.mmd.exe_path = str(exe)
        with pytest.raises(ApprovalRequired) as exc:
            process_control.launch_mmd(workspace)
        assert exc.value.request.action == "process_launch"
        assert str(exe) in exc.value.request.summary


# ---------------------------------------------------------------------------
# The MMD control tool tier, off-Windows
# ---------------------------------------------------------------------------


class TestControlToolsDegradeGracefully:
    GUI_TOOLS = [
        "mmd_status", "find_mmd_installation", "launch_mmd", "stop_mmd",
        "send_mmd_command", "set_mmd_frame", "capture_mmd_screenshot",
        "list_mmd_menus",
    ]

    @pytest.mark.parametrize("name", GUI_TOOLS)
    def test_every_gui_tool_answers_instead_of_raising(self, workspace, name):
        """An LLM on Linux must get a sentence, not a traceback.

        Called through the registry rather than the module so a tool that is
        exported but forgot its platform guard is caught.
        """

        if is_supported():  # pragma: no cover - CI is Linux
            pytest.skip("this asserts the non-Windows path")

        args = {"send_mmd_command": ("file.save",), "set_mmd_frame": (0,)}.get(name, ())
        result = M.MMD_CONTROL_TOOLS[name](*args)
        assert isinstance(result, dict)
        assert result["ok"] is False
        assert result["category"] == "unsupported"
        assert result["platform_supported"] is False

    @pytest.mark.parametrize("name", GUI_TOOLS)
    def test_the_refusal_names_the_install_extra_and_the_workaround(self, workspace, name):
        """Spec 5: never leave the user at a dead end."""

        if is_supported():  # pragma: no cover
            pytest.skip("this asserts the non-Windows path")

        args = {"send_mmd_command": ("file.save",), "set_mmd_frame": (0,)}.get(name, ())
        hint = M.MMD_CONTROL_TOOLS[name](*args)["hint"]
        assert "win32" in hint
        assert ".vmd" in hint

    def test_the_vision_tools_are_not_gated_by_platform(self, workspace, grey_png, pose):
        """Spec 4.5 only needs an image, so it must work everywhere.

        Gating these behind Windows would break the documented workflow of
        generating motion on Linux and reviewing rendered frames locally.
        """

        pose("good")
        result = M.evaluate_screenshot(str(grey_png))
        assert result["ok"] is True
        assert result["pose_detected"] is True


# ---------------------------------------------------------------------------
# Vision: measurements
# ---------------------------------------------------------------------------


class TestPoseEvaluation:
    def test_a_well_framed_subject_scores_highly_with_no_crops(self, grey_png, pose):
        pose("good")
        result = vision.evaluate_pose(str(grey_png))
        assert result.detected is True
        assert result.cropped_parts == []
        assert result.score > 0.9

    def test_landmarks_below_the_bottom_edge_are_reported_as_cropped(self, grey_png, pose):
        """Spec 4.5: detecting a cut-off limb is the headline numeric check."""

        pose("cropped")
        result = vision.evaluate_pose(str(grey_png))
        assert "left_ankle" in result.cropped_parts
        assert "right_ankle" in result.cropped_parts
        assert result.score < 0.9

    def test_a_crop_is_described_in_the_issues_list_too(self, grey_png, pose):
        """The issues list is what a human reads; it must not omit the crop."""

        pose("cropped")
        issues = " ".join(vision.evaluate_pose(str(grey_png)).issues)
        assert "ankle" in issues

    def test_an_off_centre_subject_is_measured_with_a_signed_offset(self, grey_png, pose):
        """The sign tells the loop which way to pan; an absolute value would not."""

        pose("offcentre")
        result = vision.evaluate_pose(str(grey_png))
        assert result.centering_offset > 0.2

    def test_a_centred_subject_reports_no_offset(self, grey_png, pose):
        pose("good")
        assert abs(vision.evaluate_pose(str(grey_png)).centering_offset) < 0.01

    def test_nothing_detected_is_explained_rather_than_scored_zero(self, grey_png, pose):
        """"score: 0.0" reads like a terrible shot; this is a failed measurement."""

        pose("none")
        result = vision.evaluate_pose(str(grey_png))
        assert result.detected is False
        assert result.issues
        assert "off-screen" in " ".join(result.issues)

    def test_a_missing_image_is_reported_as_such(self, workspace):
        result = vision.evaluate_pose(str(Path(workspace.workspace.root) / "nope.png"))
        assert result.detected is False
        assert any("not found" in i.lower() for i in result.issues)

    def test_the_backend_used_is_recorded(self, grey_png, pose):
        """When two estimators disagree, knowing which one ran is essential."""

        pose("good")
        assert vision.evaluate_pose(str(grey_png)).backend == "mock"

    def test_requesting_no_backend_measures_framing_without_landmarks(self, grey_png):
        vision.set_pose_backend(None)
        result = vision.evaluate_pose(str(grey_png), backend="none")
        assert result.detected is False
        assert result.backend == "none"

    def test_a_missing_mediapipe_becomes_an_install_hint_not_an_importerror(self, grey_png):
        """MediaPipe has no wheel for every Python; this must stay recoverable."""

        vision.set_pose_backend(None)
        pytest.importorskip
        try:
            import mediapipe  # noqa: F401
        except ImportError:
            pass
        else:  # pragma: no cover - environment has mediapipe
            pytest.skip("mediapipe is installed here")
        result = vision.evaluate_pose(str(grey_png), backend="mediapipe")
        assert result.detected is False
        assert any("install" in i.lower() for i in result.issues)

    def test_a_half_shot_does_not_demand_ankles(self, grey_png, pose):
        """Requiring feet in a bust shot would report every close-up as broken."""

        pose("cropped")
        full = vision.evaluate_pose(str(grey_png), shot_type="full_body")
        half = vision.evaluate_pose(str(grey_png), shot_type="half_body")
        assert full.cropped_parts
        assert half.cropped_parts == []

    def test_low_confidence_landmarks_count_as_missing(self, grey_png):
        """A landmark the estimator is guessing at is not evidence of framing."""

        def unsure_backend(_path):
            return (
                {n: vision.Landmark(name=n, x=0.5, y=0.5, visibility=0.05)
                 for n in vision.FULL_BODY_REQUIRED},
                "unsure",
            )

        vision.set_pose_backend(unsure_backend)
        result = vision.evaluate_pose(str(grey_png))
        assert "low confidence" in " ".join(result.issues).lower()

    def test_an_anatomically_impossible_skeleton_is_flagged(self, grey_png):
        """Spec 4.5: numeric detection of a broken pose, not just bad framing."""

        def squashed(_path):
            marks = {
                "left_shoulder": (0.05, 0.50), "right_shoulder": (0.95, 0.50),
                "left_hip": (0.48, 0.52), "right_hip": (0.52, 0.52),
                "nose": (0.50, 0.45),
                "left_ankle": (0.48, 0.60), "right_ankle": (0.52, 0.60),
            }
            return (
                {n: vision.Landmark(name=n, x=x, y=y, visibility=0.99)
                 for n, (x, y) in marks.items()},
                "squashed",
            )

        vision.set_pose_backend(squashed)
        issues = " ".join(vision.evaluate_pose(str(grey_png)).issues).lower()
        assert "squashed" in issues or "implausible" in issues

    def test_the_score_stays_inside_zero_and_one(self, grey_png):
        """Penalties accumulate; an unclamped score breaks every comparison."""

        def catastrophic(_path):
            return (
                {n: vision.Landmark(name=n, x=9.0, y=9.0, visibility=0.99)
                 for n in vision.FULL_BODY_REQUIRED},
                "bad",
            )

        vision.set_pose_backend(catastrophic)
        assert 0.0 <= vision.evaluate_pose(str(grey_png)).score <= 1.0

    def test_the_evaluation_is_json_safe(self, grey_png, pose):
        import json

        pose("good")
        json.dumps(vision.evaluate_pose(str(grey_png)).to_dict())


# ---------------------------------------------------------------------------
# Vision: turning measurements into advice
# ---------------------------------------------------------------------------


class TestSuggestions:
    def test_a_crop_produces_a_zoom_out(self, grey_png, pose):
        pose("cropped")
        actions = {s["action"] for s in vision.evaluate_pose(str(grey_png)).suggestions()}
        assert "zoom_out" in actions

    def test_more_cropped_parts_means_a_larger_correction(self):
        """A single clipped fingertip and a headless shot need different responses."""

        light = vision.PoseEvaluation("x", detected=True, cropped_parts=["left_wrist"])
        heavy = vision.PoseEvaluation(
            "x", detected=True,
            cropped_parts=["left_wrist", "right_wrist", "left_ankle", "right_ankle"],
        )
        light_amount = [s for s in light.suggestions() if s["action"] == "zoom_out"][0]["amount"]
        heavy_amount = [s for s in heavy.suggestions() if s["action"] == "zoom_out"][0]["amount"]
        assert heavy_amount > light_amount

    def test_an_off_centre_subject_produces_an_opposing_pan(self, grey_png, pose):
        """The correction has to point back towards centre, not deeper out."""

        pose("offcentre")
        evaluation = vision.evaluate_pose(str(grey_png))
        pan = [s for s in evaluation.suggestions() if s["action"] == "pan_x"][0]
        assert evaluation.centering_offset > 0
        assert pan["amount"] < 0

    def test_every_suggestion_carries_a_human_readable_reason(self, grey_png, pose):
        """The user is asked to approve these; "pan_x: -0.24" is not enough."""

        pose("cropped")
        for suggestion in vision.evaluate_pose(str(grey_png)).suggestions():
            assert suggestion["reason"].strip()
            assert isinstance(suggestion["amount"], float)

    def test_nothing_detected_produces_no_suggestions_at_all(self, grey_png, pose):
        """Regression: the auto-tune loop must not act on unmeasured metrics.

        Every threshold below reads a field whose dataclass default sits on the
        "problem" side of the comparison -- ``headroom == 0.0`` looks like a head
        jammed against the top edge and ``fill_ratio == 0.0`` looks like a
        subject too small -- so an undetected pose used to yield confident advice
        to pan and zoom.
        """

        pose("none")
        assert vision.evaluate_pose(str(grey_png)).suggestions() == []

    def test_a_missing_image_produces_no_suggestions_at_all(self, workspace):
        """Regression: advice about a file that was never opened.

        This previously returned "The head is almost touching the top edge" for
        a path that does not exist.
        """

        missing = str(Path(workspace.workspace.root) / "absent.png")
        assert vision.evaluate_pose(missing).suggestions() == []

    def test_lighting_advice_requires_a_luma_that_was_really_measured(self, workspace, pose):
        """Regression: an undecodable image is not a dark scene.

        Both leave ``brightness`` at a placeholder, and treating the placeholder
        as an observation produced "Scene is very dark" for a corrupt PNG.
        """

        pose("good")
        broken = Path(workspace.workspace.root) / "corrupt.png"
        broken.write_bytes(b"not actually a png")
        evaluation = vision.evaluate_pose(str(broken))
        assert evaluation.image_read is False
        actions = {s["action"] for s in evaluation.suggestions()}
        assert "increase_light" not in actions
        assert "decrease_light" not in actions

    def test_an_unmeasured_brightness_is_reported_as_null_not_as_a_number(
        self, workspace, pose
    ):
        """A number in the payload is a claim; None is an honest absence."""

        pose("good")
        broken = Path(workspace.workspace.root) / "corrupt2.png"
        broken.write_bytes(b"nope")
        payload = vision.evaluate_pose(str(broken)).to_dict()
        assert payload["brightness"] is None
        assert payload["brightness_measured"] is False

    def test_a_genuinely_dark_frame_does_get_lighting_advice(self, workspace, pose):
        """The guard above must not disable the check for real measurements."""

        from PIL import Image

        dark = Path(workspace.workspace.root) / "dark.png"
        Image.new("RGB", (32, 32), (4, 4, 4)).save(dark)
        pose("good")
        evaluation = vision.evaluate_pose(str(dark))
        assert evaluation.image_read is True
        assert "increase_light" in {s["action"] for s in evaluation.suggestions()}

    def test_a_blown_out_frame_gets_the_opposite_advice(self, workspace, pose):
        from PIL import Image

        bright = Path(workspace.workspace.root) / "bright.png"
        Image.new("RGB", (32, 32), (252, 252, 252)).save(bright)
        pose("good")
        actions = {s["action"] for s in vision.evaluate_pose(str(bright)).suggestions()}
        assert "decrease_light" in actions


# ---------------------------------------------------------------------------
# Vision: the LLM half of the hybrid loop
# ---------------------------------------------------------------------------


class TestVisionLLMPrompt:
    def test_the_prompt_states_the_measurements_as_settled_facts(self, grey_png, pose):
        """Spec 4.5: the LLM judges what numbers cannot, and re-measures nothing."""

        pose("good")
        prompt = vision.build_vision_llm_prompt(vision.evaluate_pose(str(grey_png)))
        assert "Do not re-measure" in prompt
        assert "framing score" in prompt

    def test_the_prompt_asks_for_parseable_json(self, grey_png, pose):
        """The reply is fed straight back into merge_feedback."""

        pose("good")
        prompt = vision.build_vision_llm_prompt(vision.evaluate_pose(str(grey_png)))
        assert "verdict" in prompt
        assert "camera_adjustments" in prompt

    def test_the_prompt_asks_only_subjective_questions(self, grey_png, pose):
        pose("good")
        prompt = vision.build_vision_llm_prompt(vision.evaluate_pose(str(grey_png))).lower()
        assert "composition" in prompt
        assert "lighting" in prompt or "mood" in prompt

    def test_the_directors_intent_is_included_when_given(self, grey_png, pose):
        """Without intent, "is this good?" is unanswerable."""

        pose("good")
        prompt = vision.build_vision_llm_prompt(
            vision.evaluate_pose(str(grey_png)), intent="lonely, rain, looking away"
        )
        assert "lonely, rain, looking away" in prompt

    def test_no_intent_leaves_no_empty_placeholder(self, grey_png, pose):
        pose("good")
        prompt = vision.build_vision_llm_prompt(vision.evaluate_pose(str(grey_png)))
        assert 'intent for this shot is: ""' not in prompt

    def test_a_crop_is_shouted_about_in_the_prompt(self, grey_png, pose):
        """The most important fact must not be buried in a list of decimals."""

        pose("cropped")
        prompt = vision.build_vision_llm_prompt(vision.evaluate_pose(str(grey_png)))
        assert "CUT OFF" in prompt

    def test_an_unmeasured_brightness_is_not_asserted_as_a_number(self, workspace, pose):
        """Telling the LLM "brightness: 0.50" about an unopened file is a lie."""

        pose("good")
        broken = Path(workspace.workspace.root) / "corrupt3.png"
        broken.write_bytes(b"nope")
        prompt = vision.build_vision_llm_prompt(vision.evaluate_pose(str(broken)))
        assert "NOT MEASURED" in prompt


class TestMergeFeedback:
    def test_measurements_outrank_the_llms_impression(self, grey_png, pose):
        """A measured crop is a fact; an LLM's sense of framing is not.

        When both propose a zoom, the numeric amount must survive.
        """

        pose("cropped")
        evaluation = vision.evaluate_pose(str(grey_png))
        merged = vision.merge_feedback(
            evaluation,
            {"verdict": "good",
             "camera_adjustments": [{"action": "zoom_out", "amount": 0.99}]},
        )
        zooms = [a for a in merged["adjustments"] if a["action"] == "zoom_out"]
        assert len(zooms) == 1
        assert zooms[0]["amount"] != 0.99

    def test_a_measured_crop_overrides_a_good_verdict(self, grey_png, pose):
        """The LLM often calls a cut-off foot acceptable; the measurement wins."""

        pose("cropped")
        merged = vision.merge_feedback(
            vision.evaluate_pose(str(grey_png)), {"verdict": "good"}
        )
        assert merged["verdict"] == "needs_work"

    def test_subjective_adjustments_the_numbers_missed_are_kept(self, grey_png, pose):
        """Numeric priority must not mean discarding what only a human sees."""

        pose("good")
        merged = vision.merge_feedback(
            vision.evaluate_pose(str(grey_png)),
            {"verdict": "acceptable",
             "camera_adjustments": [{"action": "roll", "amount": 3.0,
                                     "reason": "horizon feels tilted"}]},
        )
        assert any(a["action"] == "roll" for a in merged["adjustments"])

    def test_without_an_llm_reply_the_verdict_comes_from_the_score(self, grey_png, pose):
        """The loop must still function when no Vision-LLM is available."""

        pose("good")
        merged = vision.merge_feedback(vision.evaluate_pose(str(grey_png)))
        assert merged["verdict"] in {"good", "acceptable", "needs_work"}
        assert merged["objective_score"] > 0.9

    def test_convergence_requires_a_good_verdict_and_nothing_left_to_fix(self):
        """This is the auto-tune loop's stop condition, so it must be strict."""

        clean = vision.PoseEvaluation("x", detected=True, score=0.95,
                                      fill_ratio=0.4, headroom=0.15, brightness=0.5,
                                      image_read=True)
        assert vision.merge_feedback(clean)["converged"] is True

    def test_a_good_verdict_with_outstanding_fixes_has_not_converged(self, grey_png, pose):
        """Otherwise the loop stops while a measurable problem remains."""

        pose("offcentre")
        merged = vision.merge_feedback(vision.evaluate_pose(str(grey_png)),
                                       {"verdict": "good"})
        assert merged["adjustments"]
        assert merged["converged"] is False

    def test_the_llms_reasoning_is_preserved_for_the_user(self, grey_png, pose):
        pose("good")
        merged = vision.merge_feedback(
            vision.evaluate_pose(str(grey_png)),
            {"verdict": "acceptable", "reasons": ["the pose reads as stiff"]},
        )
        assert merged["llm_reasons"] == ["the pose reads as stiff"]

    def test_a_malformed_llm_reply_does_not_break_the_merge(self, grey_png, pose):
        """LLM JSON is untrusted input: missing keys must not raise."""

        pose("good")
        for reply in ({}, {"verdict": "good"}, {"camera_adjustments": []}):
            merged = vision.merge_feedback(vision.evaluate_pose(str(grey_png)), reply)
            assert "verdict" in merged


class TestEvaluateSequence:
    def test_a_sequence_reports_the_worst_frames_not_just_an_average(
        self, workspace, grey_png, pose
    ):
        """One broken frame in 300 must not be averaged into invisibility."""

        pose("cropped")
        result = vision.evaluate_sequence([str(grey_png)] * 4)
        assert result["frame_count"] == 4
        assert result["detected_count"] == 4
        assert result["worst_frames"]

    def test_at_most_three_worst_frames_are_returned(self, grey_png, pose):
        """A 10-minute PV is 18000 frames; the payload must stay bounded."""

        pose("cropped")
        result = vision.evaluate_sequence([str(grey_png)] * 50)
        assert len(result["worst_frames"]) <= 3

    def test_undetected_frames_are_counted_but_not_scored(self, grey_png, pose):
        """Averaging in a 0.0 from a failed detection would slander the shot."""

        pose("none")
        result = vision.evaluate_sequence([str(grey_png)] * 3)
        assert result["frame_count"] == 3
        assert result["detected_count"] == 0
        assert result["mean_score"] == 0.0

    def test_issues_are_deduplicated_across_frames(self, grey_png, pose):
        """The same crop on 300 frames is one problem, not 300."""

        pose("cropped")
        result = vision.evaluate_sequence([str(grey_png)] * 20)
        assert len(result["all_issues"]) == len(set(result["all_issues"]))

    def test_an_empty_sequence_is_not_a_division_by_zero(self):
        result = vision.evaluate_sequence([])
        assert result["frame_count"] == 0
        assert result["mean_score"] == 0.0


# ---------------------------------------------------------------------------
# The two-phase vision tool
# ---------------------------------------------------------------------------


class TestVisionFeedbackTool:
    def test_the_first_call_returns_a_prompt_and_asks_to_be_called_again(
        self, workspace, grey_png, pose
    ):
        """The server cannot call a Vision-LLM itself, so the client must."""

        pose("good")
        result = M.vision_feedback_prompt(str(grey_png), intent="energetic")
        assert result["ok"] is True
        assert result["stage"] == "awaiting_llm"
        assert "energetic" in result["llm_prompt"]
        assert "re-call this tool" in result["instruction"]

    def test_the_second_call_merges_the_verdict_into_concrete_fixes(
        self, workspace, grey_png, pose
    ):
        pose("cropped")
        result = M.vision_feedback_prompt(
            str(grey_png),
            llm_response={"verdict": "good", "reasons": ["looks fine to me"]},
        )
        assert result["stage"] == "merged"
        assert result["verdict"] == "needs_work"
        assert result["adjustments"]

    def test_evaluate_screenshot_includes_the_prompt_and_the_suggestions(
        self, workspace, grey_png, pose
    ):
        """One call should give an LLM everything it needs to proceed."""

        pose("cropped")
        result = M.evaluate_screenshot(str(grey_png))
        assert result["ok"] is True
        assert result["suggestions"]
        assert result["llm_prompt"]

    def test_a_frame_with_no_skeleton_suggests_installing_the_vision_extra(
        self, workspace, grey_png, pose
    ):
        """The commonest cause is a missing dependency, so say so."""

        pose("none")
        result = M.evaluate_screenshot(str(grey_png))
        assert result["ok"] is True
        assert "vision" in result["hint"]

    def test_an_image_outside_the_sandbox_is_refused(self, workspace, tmp_path):
        """Spec 5: the workspace restriction applies to reads as well as writes."""

        outside = tmp_path / "outside.png"
        outside.write_bytes(b"x")
        result = M.evaluate_screenshot(str(outside))
        assert result["ok"] is False
        assert result["error"]

    def test_the_tool_never_raises_for_a_missing_image(self, workspace):
        result = M.evaluate_screenshot(
            str(Path(workspace.workspace.root) / "does_not_exist.png")
        )
        assert isinstance(result, dict)
        assert result["ok"] is False
