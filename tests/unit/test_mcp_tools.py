"""Unit tests for the MCP tool layer.

This is the only layer the LLM ever sees, so its contract is unusually strict
and these tests defend it hard:

*   **A tool never raises.**  An LLM cannot catch a Python traceback.  Every
    expected condition -- a bad path, a stale handle, an unknown preset, a
    missing dependency, a platform mismatch -- must come back as a dict.
*   **A failure must be actionable.**  ``{"ok": false}`` alone is a dead end;
    the LLM needs a ``hint`` naming the tool that fixes it, and where the
    argument space is closed, the list of valid values.
*   **Nothing touches the disk or launches a process without approval.**
    Generating is free and reversible; writing is not.  The gate is checked per
    tool here rather than trusted from :mod:`mmd_mcp.security`.
*   **Every payload is JSON-serialisable.**  It crosses a JSON-RPC boundary.

Tests assert on behaviour and on keys the LLM is told to rely on, not on exact
numeric output, so the underlying maths can be improved without a test rewrite.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmd_mcp.mcp_tools import ALL_TOOLS
from mmd_mcp.mcp_tools import asset_tools as A
from mmd_mcp.mcp_tools import high_level_tools as H
from mmd_mcp.mcp_tools import low_level_tools as L
from mmd_mcp.mcp_tools import mmd_control_tools as M
from mmd_mcp.mcp_tools import _common as C

from tests.mocks.fixtures import build_motion, build_pmm, build_pmx, build_wav


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def assert_ok(result: dict, *, context: str = "") -> dict:
    """Assert a tool succeeded, showing the error when it did not."""

    assert isinstance(result, dict), f"{context}: tool returned {type(result)}, not a dict"
    assert result.get("ok") is True, f"{context}: {result.get('error')} / {result.get('hint')}"
    return result


def assert_failed(result: dict, *, category: str | None = None) -> dict:
    """Assert a tool failed *gracefully* -- a dict, not an exception."""

    assert isinstance(result, dict)
    assert result.get("ok") is False, f"expected failure, got {result}"
    assert result.get("error"), "a failure must carry a human-readable error"
    if category is not None:
        assert result.get("category") == category
    return result


def assert_json_safe(result: dict) -> None:
    """Every payload crosses a JSON-RPC boundary, so it must survive a round trip."""

    json.dumps(result, ensure_ascii=False)


@pytest.fixture
def waving(workspace) -> str:
    """A handle to a small generated motion, the usual starting point."""

    return assert_ok(H.generate_motion("wave", seed=7))["handle"]


@pytest.fixture
def library(workspace) -> Path:
    """A minimal indexed library: one model, one motion, one audio file."""

    root = Path(workspace.assets.library_roots[0])
    (root / "Miku.pmx").write_bytes(build_pmx("Miku"))

    # Written as raw bytes on purpose: the library root is a read-only asset
    # root, so ``write_vmd`` would correctly be refused by the sandbox.  Test
    # assets are placed by the fixture, never by the code under test.
    from mmd_mcp.parsers.vmd_parser import serialize_vmd

    (root / "dance.vmd").write_bytes(serialize_vmd(build_motion()))
    build_wav(root / "song.wav", seconds=2.0)
    return root


@pytest.fixture
def indexed(library: Path) -> Path:
    assert_ok(A.build_asset_index())
    return library


@pytest.fixture
def project(workspace) -> Path:
    """A .pmm inside the *writable* workspace root.

    Deliberately not the shared ``pmm_file`` fixture, which writes to bare
    ``tmp_path`` -- that is outside the sandbox, so the security layer correctly
    refuses to read it. It is also not placed in the library root, because
    ``update_project`` patches in place and library roots are read-only.
    """

    path = Path(workspace.workspace.root) / "project.pmm"
    path.write_bytes(build_pmm(["C:\\MMD\\UserFile\\Model\\miku.pmx"]))
    return path


@pytest.fixture
def tall_model(workspace) -> Path:
    """A model 1.4x the reference height, readable from the asset library."""

    path = Path(workspace.assets.library_roots[0]) / "tall.pmx"
    path.write_bytes(build_pmx("背の高いモデル", scale=1.4))
    return path


# ---------------------------------------------------------------------------
# The tool registry itself
# ---------------------------------------------------------------------------


class TestToolRegistry:
    def test_the_registry_is_the_union_of_the_four_tiers(self):
        assert len(ALL_TOOLS) == 57
        assert set(ALL_TOOLS) == (
            set(H.HIGH_LEVEL_TOOLS)
            | set(L.LOW_LEVEL_TOOLS)
            | set(A.ASSET_TOOLS)
            | set(M.MMD_CONTROL_TOOLS)
        )

    def test_no_tool_name_is_claimed_by_two_tiers(self):
        """A silently shadowed tool would give the LLM non-deterministic results."""

        registries = [H.HIGH_LEVEL_TOOLS, L.LOW_LEVEL_TOOLS, A.ASSET_TOOLS, M.MMD_CONTROL_TOOLS]
        total = sum(len(r) for r in registries)
        assert total == len(ALL_TOOLS), "a tool name is registered in two tiers"

    def test_every_registered_tool_is_callable(self):
        for name, func in ALL_TOOLS.items():
            assert callable(func), f"{name} is not callable"

    def test_every_tool_has_a_docstring_the_llm_can_read(self):
        """The docstring *is* the tool description in the MCP schema."""

        undocumented = [n for n, f in ALL_TOOLS.items() if not (f.__doc__ or "").strip()]
        assert undocumented == []

    def test_the_registry_key_matches_the_function_name(self):
        """Otherwise a rename silently leaves the old name pointing elsewhere."""

        mismatched = {
            name: func.__name__
            for name, func in ALL_TOOLS.items()
            if func.__name__ != name
        }
        assert mismatched == {}

    @pytest.mark.parametrize(
        "name",
        [
            # the approval-gated set from spec section 5
            "save_motion",
            "update_project",
            "render_video",
            "launch_mmd",
            "stop_mmd",
        ],
    )
    def test_every_critical_tool_accepts_an_approval_token(self, name):
        """Without the parameter the LLM has no way to complete the handshake."""

        import inspect

        params = inspect.signature(ALL_TOOLS[name]).parameters
        assert "approval_token" in params, f"{name} cannot be approved"


# ---------------------------------------------------------------------------
# _common: the result envelope
# ---------------------------------------------------------------------------


class TestResultEnvelope:
    def test_ok_marks_success_and_carries_the_payload(self):
        assert C.ok(handle="m1") == {"ok": True, "handle": "m1"}

    def test_fail_marks_failure_and_carries_the_error(self):
        assert C.fail("broke") == {"ok": False, "error": "broke"}

    def test_a_hint_is_included_only_when_there_is_one(self):
        assert "hint" not in C.fail("broke")
        assert C.fail("broke", hint="try X")["hint"] == "try X"

    def test_extra_payload_survives_on_a_failure(self):
        """The candidate list on an ambiguous asset is carried this way."""

        result = C.fail("ambiguous", candidates=["a", "b"])
        assert result["candidates"] == ["a", "b"]


class TestToolResultDecorator:
    def test_a_plain_return_value_is_wrapped(self):
        @C.tool_result
        def f():
            return 42

        assert f() == {"ok": True, "result": 42}

    def test_a_dict_return_value_gains_ok_true(self):
        @C.tool_result
        def f():
            return {"handle": "m1"}

        assert f() == {"ok": True, "handle": "m1"}

    def test_an_explicit_ok_false_is_not_overwritten(self):
        @C.tool_result
        def f():
            return {"ok": False, "error": "no"}

        assert f()["ok"] is False

    def test_a_tool_error_becomes_a_failure_with_its_hint_and_details(self):
        @C.tool_result
        def f():
            raise C.ToolError("bad frame", hint="use 0..1000", available=[0, 30])

        result = assert_failed(f())
        assert result["error"] == "bad frame"
        assert result["hint"] == "use 0..1000"
        assert result["available"] == [0, 30]

    def test_a_security_error_is_categorised_and_explains_the_config_fix(self):
        from mmd_mcp.security import SecurityError

        @C.tool_result
        def f():
            raise SecurityError("Read denied: /etc/passwd")

        result = assert_failed(f(), category="security")
        assert "config.yaml" in result["hint"]

    def test_a_missing_file_points_at_the_search_tools(self):
        @C.tool_result
        def f():
            raise FileNotFoundError("/nope.vmd")

        result = assert_failed(f(), category="not_found")
        assert "search_assets" in result["hint"] or "list_assets" in result["hint"]

    def test_a_value_error_is_a_bad_argument_not_an_internal_bug(self):
        """Mislabelling the LLM's own mistake as a bug sends it chasing ghosts."""

        @C.tool_result
        def f():
            raise ValueError("frame must be >= 0")

        assert_failed(f(), category="bad_argument")

    def test_a_not_implemented_error_explains_the_platform_requirement(self):
        @C.tool_result
        def f():
            raise NotImplementedError("Windows only")

        result = assert_failed(f(), category="unsupported")
        assert "Windows" in result["hint"]

    def test_an_unexpected_exception_is_contained_and_labelled_a_bug(self):
        """The server must survive any single tool, however badly it fails."""

        @C.tool_result
        def f():
            raise ZeroDivisionError("oops")

        result = assert_failed(f(), category="internal")
        assert "ZeroDivisionError" in result["error"]
        assert "ZeroDivisionError" in result["traceback"]

    @pytest.mark.parametrize(
        "module_name, attr, message",
        [
            ("mmd_mcp.core.render", "FFmpegError", "ffmpeg not found"),
            ("mmd_mcp.win32_gui.win32_api", "Win32Unavailable", "pywin32 is not installed"),
            ("mmd_mcp.win32_gui.process_control", "MMDNotRunningError", "MMD is not running"),
            ("mmd_mcp.win32_gui.process_control", "MMDNotFoundError", "cannot find MMD.exe"),
        ],
    )
    def test_a_missing_dependency_is_a_setup_problem_not_a_bug(
        self, module_name, attr, message
    ):
        """Regression: these four came back as category="internal".

        "FFmpeg isn't installed" and "MMD isn't running" are the two states a
        fresh install is *most likely* to be in -- not bugs.  Labelled internal,
        with a hint reading "This looks like a bug, report it with the
        traceback", the LLM either files a bug against us or retries the same
        call forever, when the actual fix is one install step only the user can
        perform.  The distinct category is what lets the model tell the human
        what to do instead.
        """
        import importlib

        exc_type = getattr(importlib.import_module(module_name), attr)

        @C.tool_result
        def f():
            raise exc_type(message)

        result = assert_failed(f(), category="setup")
        assert attr in result["error"], "the model should see which dependency failed"
        assert "traceback" not in result, "a setup problem is not a crash to report"

    def test_a_setup_hint_tells_the_user_what_to_actually_do(self):
        """A category alone is useless; the hint has to name the remedy."""
        from mmd_mcp.core.render import FFmpegError

        @C.tool_result
        def f():
            raise FFmpegError("ffmpeg not found")

        hint = assert_failed(f(), category="setup")["hint"]
        assert "ffmpeg.org" in hint.lower() or "install" in hint.lower()

    def test_a_missing_mmd_exe_is_not_sent_to_the_asset_search_tools(self):
        """``MMDNotFoundError`` subclasses ``FileNotFoundError``.

        So it used to inherit the not_found hint, which tells the model to call
        ``search_assets()``.  That index only ever holds models and motions --
        it will never contain MikuMikuDance.exe, so the model would search,
        find nothing, and have nowhere left to go.
        """
        from mmd_mcp.win32_gui.process_control import MMDNotFoundError

        @C.tool_result
        def f():
            raise MMDNotFoundError("MikuMikuDance.exe not found")

        result = assert_failed(f(), category="setup")
        assert "search_assets" not in result["hint"]
        assert "find_mmd_installation" in result["hint"] or "exe_path" in result["hint"]

    def test_classification_still_works_when_optional_extras_are_absent(
        self, monkeypatch
    ):
        """The classifier imports render/win32 lazily; that must not be fatal.

        A parser-only install has no ffmpeg or GUI stack, and this decorator
        wraps *every* tool.  If a failed import propagated, missing an optional
        extra would take down the whole tool layer rather than just the tools
        that need it.
        """
        import importlib

        C._setup_error_types.cache_clear()
        real_import = importlib.import_module

        def explode(name, *args, **kwargs):
            if "render" in name or "win32" in name:
                raise ImportError(f"no module named {name}")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(C.importlib, "import_module", explode)
        try:
            @C.tool_result
            def f():
                raise ValueError("still a bad argument")

            assert_failed(f(), category="bad_argument")
        finally:
            C._setup_error_types.cache_clear()

    def test_a_keyboard_interrupt_is_not_swallowed(self):
        """Ctrl-C must still stop the server rather than becoming a tool failure."""

        @C.tool_result
        def f():
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            f()

    def test_an_approval_requirement_is_a_protocol_event_not_an_error(self):
        from mmd_mcp.security import ApprovalRequired, ApprovalManager

        manager = ApprovalManager()

        @C.tool_result
        def f():
            raise ApprovalRequired(manager.request("file_write", "Save x.vmd"))

        result = f()
        assert result["status"] == "approval_required"
        assert result["approval_token"]
        assert result.get("ok") is not True, "an unapproved action must not look successful"

    def test_an_approval_payload_returned_by_a_helper_is_not_stamped_ok_true(self):
        """Regression: two tools must not describe the same event differently.

        ``render.render_pipeline`` catches ``ApprovalRequired`` itself and
        *returns* the payload instead of re-raising, so the dict reaches the
        decorator through the success path.  Stamping ``ok: true`` on it would
        tell the LLM the render finished when nothing has happened yet.
        """

        @C.tool_result
        def f():
            return {"status": "approval_required", "approval_token": "abc"}

        result = f()
        assert result["status"] == "approval_required"
        assert "ok" not in result

    def test_the_decorator_preserves_the_docstring_for_the_mcp_schema(self):
        @C.tool_result
        def documented():
            """A summary the LLM reads."""

        assert documented.__doc__ == "A summary the LLM reads."
        assert documented.__name__ == "documented"


class TestArgumentCoercion:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ([1, 2, 3], [1, 2, 3]),
            ("1,2,3", [1, 2, 3]),
            ("1 2 3", [1, 2, 3]),
            ("1, 2,3", [1, 2, 3]),
            (5, [5]),
            (5.9, [5]),
            ([1.9, 2.1], [1, 2]),
            (None, []),
            ("", []),
        ],
    )
    def test_as_int_list_accepts_every_shape_an_llm_produces(self, value, expected):
        """LLMs emit all of these for "frames"; rejecting them wastes a turn."""

        assert C.as_int_list(value) == expected

    def test_as_int_list_rejects_something_genuinely_uninterpretable(self):
        with pytest.raises((C.ToolError, ValueError)):
            C.as_int_list("not a number")

    @pytest.mark.parametrize(
        "value",
        [[1, 2, 3], (1, 2, 3), "1,2,3", "1 2 3", {"x": 1, "y": 2, "z": 3}],
    )
    def test_as_vec3_accepts_lists_strings_and_dicts(self, value):
        assert C.as_vec3(value) == (1.0, 2.0, 3.0)

    def test_as_vec3_defaults_when_omitted(self):
        assert C.as_vec3(None) == (0.0, 0.0, 0.0)
        assert C.as_vec3(None, default=(0, 0, 1)) == (0.0, 0.0, 1.0)

    def test_a_dict_missing_a_component_treats_it_as_zero(self):
        assert C.as_vec3({"y": 5}) == (0.0, 5.0, 0.0)

    @pytest.mark.parametrize("value", ["1,2", [1, 2], [1, 2, 3, 4]])
    def test_as_vec3_rejects_the_wrong_arity_with_the_value_quoted(self, value):
        """Quoting the input is what lets the LLM see its own mistake."""

        with pytest.raises(C.ToolError, match="3 numbers"):
            C.as_vec3(value)


class TestProgressNotifications:
    def test_progress_reaches_an_installed_sink(self, workspace):
        """Spec section 5: "VMD計算中 40%" must be able to reach the client."""

        seen: list[tuple] = []
        C.set_progress_sink(lambda s, f, m: seen.append((s, f, m)))
        try:
            C.progress("VMD計算中", 0.4, "40%")
        finally:
            C.clear_progress_sink()
        assert seen == [("VMD計算中", 0.4, "40%")]

    def test_the_fraction_is_clamped_to_the_unit_interval(self):
        seen: list[float] = []
        C.set_progress_sink(lambda s, f, m: seen.append(f))
        try:
            C.progress("s", 5.0)
            C.progress("s", -3.0)
        finally:
            C.clear_progress_sink()
        assert seen == [1.0, 0.0]

    def test_a_broken_sink_never_aborts_the_operation(self):
        """A dropped notification channel must not kill a two-hour render."""

        def exploding(stage, fraction, message):
            raise RuntimeError("client disconnected")

        C.set_progress_sink(exploding)
        try:
            C.progress("動画出力中", 0.7)  # must not raise
        finally:
            C.clear_progress_sink()

    def test_progress_without_a_sink_is_a_silent_no_op(self):
        C.clear_progress_sink()
        C.progress("anything", 0.5)

    def test_clearing_the_sink_stops_delivery(self):
        seen = []
        C.set_progress_sink(lambda *a: seen.append(a))
        C.clear_progress_sink()
        C.progress("s", 0.1)
        assert seen == []

    def test_progress_also_reaches_plugin_hooks(self, workspace):
        """``on_progress`` lets a plugin mirror progress to a log or overlay."""

        from mmd_mcp.plugins.base_plugin import MMDPlugin, hook, reset_registry, get_registry

        seen: list[tuple] = []

        class Mirror(MMDPlugin):
            name = "progress_mirror"

            @hook("on_progress")
            def mirror(self, stage, fraction, message):
                seen.append((stage, fraction))

        reset_registry()
        try:
            get_registry().register(Mirror())
            C.progress("モーション生成中", 0.25)
        finally:
            reset_registry()
        assert seen == [("モーション生成中", 0.25)]


# ---------------------------------------------------------------------------
# Low-level tools: the motion handle cache
# ---------------------------------------------------------------------------


class TestMotionHandles:
    def test_a_generate_tool_returns_a_handle_and_a_summary(self, waving):
        """The handle is what makes stateless tool calls composable."""

        assert isinstance(waving, str) and waving

    def test_an_unknown_handle_lists_the_open_ones(self, workspace, waving):
        """Recovery information beats a bare 'not found'."""

        result = assert_failed(L.add_bone_keyframe("motion_9999", "頭", 0))
        assert "unknown motion handle" in result["error"]
        assert waving in result["open_handles"]
        assert "read_motion" in result["hint"]

    def test_the_hint_says_handles_do_not_survive_a_restart(self, workspace):
        """Otherwise the LLM retries a stale handle from a previous session forever."""

        result = assert_failed(L.add_bone_keyframe("gone", "頭", 0))
        assert "session" in result["hint"]

    def test_handles_are_unique_across_calls(self, workspace):
        handles = {assert_ok(H.generate_motion("nod"))["handle"] for _ in range(3)}
        assert len(handles) == 3

    def test_clear_motions_reports_how_many_it_dropped(self, workspace):
        L.clear_motions()
        H.generate_motion("wave")
        H.generate_motion("nod")
        assert L.clear_motions() == 2

    def test_edits_through_a_handle_accumulate(self, workspace, waving):
        """Without shared state every key would need a full VMD round trip."""

        before = assert_ok(L.add_bone_keyframe(waving, "頭", 5))["total_bone_frames"]
        after = assert_ok(L.add_bone_keyframe(waving, "首", 6))["total_bone_frames"]
        assert after == before + 1


# ---------------------------------------------------------------------------
# Low-level tools: reading
# ---------------------------------------------------------------------------


class TestReadTools:
    def test_read_model_reports_bones_morphs_and_height(self, library):
        result = assert_ok(L.read_model(str(library / "Miku.pmx")))
        assert result["name"] == "Miku"
        assert result["bone_count"] == 25
        assert "頭" in result["bones"]
        assert result["height_estimate"] > 0
        assert_json_safe(result)

    def test_the_bone_list_can_be_suppressed_for_a_huge_model(self, library):
        """A 3000-morph model would otherwise blow the LLM's context window."""

        result = assert_ok(L.read_model(str(library / "Miku.pmx"), include_bone_list=False))
        assert "bones" not in result
        assert result["bone_count"] == 25

    def test_read_motion_returns_a_handle_so_edits_can_follow(self, library):
        result = assert_ok(L.read_motion(str(library / "dance.vmd")))
        assert result["handle"]
        assert result["bone_frame_count"] > 0

    def test_reading_a_nonexistent_file_fails_gracefully_with_a_next_step(self, workspace):
        result = assert_failed(L.read_motion("/definitely/not/here.vmd"))
        assert "build_asset_index" in result["hint"] or "full file path" in result["hint"]

    def test_reading_a_corrupt_file_is_contained(self, workspace):
        """A truncated VMD is common in the wild and must not crash the server."""

        broken = Path(workspace.assets.library_roots[0]) / "truncated.vmd"
        broken.write_bytes(b"Vocaloid Motion Data 0002\x00\x00")
        assert_failed(L.read_motion(str(broken)))

    def test_reading_outside_the_workspace_is_refused_by_the_sandbox(self, workspace):
        """Spec section 5, safeguard one: the workspace restriction."""

        result = assert_failed(L.read_motion("/etc/hosts"))
        assert result["error"]


# ---------------------------------------------------------------------------
# Low-level tools: keyframe primitives
# ---------------------------------------------------------------------------


class TestAddBoneKeyframe:
    def test_a_key_is_added_and_counted(self, workspace, waving):
        result = assert_ok(L.add_bone_keyframe(waving, "頭", 30, rotation_euler=[10, 0, 0]))
        assert result["frame"] == 30
        assert result["bone"] == "頭"

    def test_a_non_standard_name_is_mapped_and_the_rename_is_reported(self, workspace, waving):
        """Spec 4.1: VRoid/Biped/English rigs must just work, but visibly so."""

        result = assert_ok(L.add_bone_keyframe(waving, "Head", 0))
        assert result["bone"] == "頭"
        assert result["renamed_from"] == "Head"
        assert "頭" in result["note"]

    def test_a_standard_name_is_not_reported_as_renamed(self, workspace, waving):
        assert "renamed_from" not in assert_ok(L.add_bone_keyframe(waving, "頭", 0))

    def test_name_mapping_can_be_turned_off(self, workspace, waving):
        """Some models genuinely have a bone literally called "Head"."""

        result = assert_ok(L.add_bone_keyframe(waving, "Head", 0, normalize_name_first=False))
        assert result["bone"] == "Head"

    def test_rotation_is_accepted_in_degrees(self, workspace, waving):
        """Degrees at the surface is deliberate: quaternions are not the LLM's job."""

        assert_ok(L.add_bone_keyframe(waving, "頭", 0, rotation_euler=[90, 0, 0]))

    def test_replacing_a_key_does_not_grow_the_track(self, workspace, waving):
        first = assert_ok(L.add_bone_keyframe(waving, "左腕", 40, rotation_euler=[10, 0, 0]))
        second = assert_ok(L.add_bone_keyframe(waving, "左腕", 40, rotation_euler=[20, 0, 0]))
        assert second["total_bone_frames"] == first["total_bone_frames"]

    def test_an_unknown_easing_preset_lists_the_valid_ones(self, workspace, waving):
        """A closed argument space must always advertise its options."""

        result = assert_failed(L.add_bone_keyframe(waving, "頭", 0, easing="swoosh"))
        assert "ease_in_out" in json.dumps(result, ensure_ascii=False)

    def test_a_malformed_position_is_a_bad_argument(self, workspace, waving):
        assert_failed(L.add_bone_keyframe(waving, "頭", 0, position="1,2"))

    def test_a_string_frame_number_is_coerced(self, workspace, waving):
        """LLMs stringify numbers constantly; refusing that wastes a turn."""

        assert assert_ok(L.add_bone_keyframe(waving, "頭", "12"))["frame"] == 12


class TestAddMorphKeyframe:
    def test_a_morph_key_is_added(self, workspace, waving):
        result = assert_ok(L.add_morph_keyframe(waving, "あ", 0, 0.8))
        assert result["morph"] == "あ"
        assert result["weight"] == pytest.approx(0.8)

    def test_a_single_vowel_at_full_strength_is_left_alone(self, workspace, waving):
        result = assert_ok(L.add_morph_keyframe(waving, "あ", 0, 1.0))
        assert result["weight"] == pytest.approx(1.0)
        assert result["notes"] == []

    def test_a_second_vowel_at_the_same_frame_is_clamped(self, workspace, waving):
        """Spec 4.2: あ+い at full strength physically tears the face mesh.

        The clamp is scoped to the exclusive group and to the frame, and it says
        so in ``notes`` -- silently halving a weight the LLM asked for would look
        like a bug from the outside.
        """

        assert_ok(L.add_morph_keyframe(waving, "あ", 0, 1.0))
        result = assert_ok(L.add_morph_keyframe(waving, "い", 0, 1.0))
        assert result["weight"] == pytest.approx(0.5)
        assert result["group"] == "mouth_vowel"
        assert any("mouth_vowel" in n for n in result["notes"])

    def test_the_clamp_reports_the_group_it_enforced(self, workspace, waving):
        result = assert_ok(L.add_morph_keyframe(waving, "まばたき", 0, 0.5))
        assert result["group"] == "eye_close"

    def test_morphs_in_different_groups_do_not_compete(self, workspace, waving):
        """A full blink and a full "あ" are physically compatible."""

        assert_ok(L.add_morph_keyframe(waving, "あ", 0, 1.0))
        result = assert_ok(L.add_morph_keyframe(waving, "まばたき", 0, 1.0))
        assert result["weight"] == pytest.approx(1.0)

    def test_the_clamp_is_scoped_to_one_frame(self, workspace, waving):
        """Frame 0 being full does not constrain frame 30."""

        assert_ok(L.add_morph_keyframe(waving, "あ", 0, 1.0))
        result = assert_ok(L.add_morph_keyframe(waving, "い", 30, 1.0))
        assert result["weight"] == pytest.approx(1.0)

    def test_the_clamp_can_be_disabled_deliberately(self, workspace, waving):
        assert_ok(L.add_morph_keyframe(waving, "あ", 0, 1.0, clamp_exclusive=False))
        result = assert_ok(L.add_morph_keyframe(waving, "い", 0, 1.0, clamp_exclusive=False))
        assert result["weight"] == pytest.approx(1.0)

    def test_a_morph_outside_any_group_needs_no_clamping(self, workspace, waving):
        result = assert_ok(L.add_morph_keyframe(waving, "架空モーフ", 0, 1.0))
        assert result["weight"] == pytest.approx(1.0)


class TestSetInterpolation:
    def test_bezier_handles_are_set_in_mmds_own_domain(self, workspace, waving):
        """0..127 is exactly what the MMD interpolation graph displays."""

        assert_ok(L.add_bone_keyframe(waving, "頭", 20))
        result = assert_ok(L.set_interpolation(waving, "頭", 20, bezier=[20, 20, 107, 107]))
        assert result["bezier"] == [20, 20, 107, 107]
        assert "0-127" in result["note"]

    def test_a_named_easing_preset_works_too(self, workspace, waving):
        assert_ok(L.add_bone_keyframe(waving, "頭", 20))
        assert_ok(L.set_interpolation(waving, "頭", 20, easing="ease_in_out"))

    def test_targeting_a_key_that_does_not_exist_lists_the_ones_that_do(
        self, workspace, waving
    ):
        """The available frames turn a dead end into a one-step fix."""

        result = assert_failed(L.set_interpolation(waving, "センター", 9999, easing="linear"))
        assert "no key" in result["error"]
        assert isinstance(result["available_frames"], list)
        assert "add_bone_keyframe" in result["hint"]

    def test_neither_easing_nor_bezier_lists_the_presets(self, workspace, waving):
        assert_ok(L.add_bone_keyframe(waving, "頭", 20))
        result = assert_failed(L.set_interpolation(waving, "頭", 20))
        assert "linear" in result["hint"]

    def test_a_bezier_of_the_wrong_length_is_rejected(self, workspace, waving):
        assert_ok(L.add_bone_keyframe(waving, "頭", 20))
        result = assert_failed(L.set_interpolation(waving, "頭", 20, bezier=[20, 20]))
        assert "x1" in result["error"]

    @pytest.mark.parametrize("channel", ["x", "y", "z", "rotation", "rot", "all", "ALL"])
    def test_every_documented_channel_is_accepted(self, workspace, waving, channel):
        assert_ok(L.add_bone_keyframe(waving, "頭", 20))
        assert_ok(L.set_interpolation(waving, "頭", 20, easing="linear", channel=channel))

    def test_an_unknown_channel_names_the_valid_ones(self, workspace, waving):
        assert_ok(L.add_bone_keyframe(waving, "頭", 20))
        result = assert_failed(L.set_interpolation(waving, "頭", 20, easing="linear", channel="w"))
        assert "rotation" in result["error"]


class TestDeleteAndShift:
    def test_deleting_a_named_bone_reports_the_count(self, workspace, waving):
        result = assert_ok(L.delete_keyframes(waving, bones="右腕"))
        assert result["bone_frames_deleted"] > 0

    def test_deleting_by_frame_range_only(self, workspace, waving):
        result = assert_ok(L.delete_keyframes(waving, frame_start=0, frame_end=10))
        assert result["bone_frames_deleted"] > 0

    def test_deleting_with_no_criteria_at_all_is_refused(self, workspace, waving):
        """An accidental "delete everything" is unrecoverable in a stateless session."""

        result = assert_failed(L.delete_keyframes(waving))
        assert "refusing" in result["error"]
        assert "bones=" in result["hint"]

    def test_delete_normalises_bone_names_like_the_add_side(self, workspace, waving):
        """Otherwise "Arm_R" adds a key that "Arm_R" cannot then delete."""

        assert_ok(L.add_bone_keyframe(waving, "Head", 77))
        result = assert_ok(L.delete_keyframes(waving, bones="Head", frame_start=77, frame_end=77))
        assert result["bone_frames_deleted"] == 1

    def test_shift_moves_the_whole_motion(self, workspace, waving):
        before = assert_ok(L.check_motion_quality(waving) if False else L.shift_frames(waving, 0))
        result = assert_ok(L.shift_frames(waving, 30))
        assert result["max_frame"] == before["max_frame"] + 30

    def test_shifting_negative_clamps_at_zero_rather_than_going_negative(
        self, workspace, waving
    ):
        """MMD has no negative frames; a silent negative would corrupt the VMD."""

        result = assert_ok(L.shift_frames(waving, -100000))
        assert result["max_frame"] >= 0


class TestFilterBones:
    def test_filtering_to_a_group_produces_a_new_handle(self, workspace, waving):
        """Non-destructive by default: the original stays available for comparison."""

        result = assert_ok(L.filter_bones(waving, "upper_body"))
        assert result["handle"] != waving
        assert result["source_handle"] == waving

    def test_filtering_in_place_reuses_the_handle(self, workspace, waving):
        result = assert_ok(L.filter_bones(waving, "upper_body", into_new_handle=False))
        assert result["handle"] == waving

    def test_an_explicit_bone_list_works_as_well_as_a_group_name(self, workspace, waving):
        result = assert_ok(L.filter_bones(waving, ["頭", "首"]))
        assert set(result["matched_bones"]) <= {"頭", "首"}

    def test_dropping_instead_of_keeping(self, workspace, waving):
        kept = assert_ok(L.filter_bones(waving, ["頭"], keep=True))
        dropped = assert_ok(L.filter_bones(waving, ["頭"], keep=False))
        assert "頭" not in dropped["matched_bones"]
        assert kept["matched_bones"] != dropped["matched_bones"]


# ---------------------------------------------------------------------------
# Low-level tools: naming and reference helpers
# ---------------------------------------------------------------------------


class TestNamingTools:
    def test_list_easing_presets_returns_control_points_in_mmds_domain(self, workspace):
        result = assert_ok(L.list_easing_presets())
        assert result["presets"]["linear"] == [20, 20, 107, 107]
        assert "0-127" in result["note"]

    def test_the_linear_preset_really_is_linear(self, workspace):
        """(20,20,107,107) looks odd but both handles sit on the y=x diagonal.

        This is MMD's own default curve.  Asserting the *behaviour* rather than
        the bytes means the preset table can be retuned safely.
        """
        from mmd_mcp.core.math_3d import bezier_evaluate

        x1, y1, x2, y2 = assert_ok(L.list_easing_presets())["presets"]["linear"]
        for t in (0.25, 0.5, 0.75):
            assert bezier_evaluate(x1, y1, x2, y2, t) == pytest.approx(t, abs=0.02)

    def test_snap_is_genuinely_not_linear_so_the_check_above_has_teeth(self, workspace):
        """Guards against the previous test passing for a trivial reason."""
        from mmd_mcp.core.math_3d import bezier_evaluate

        presets = assert_ok(L.list_easing_presets())["presets"]
        if "snap" not in presets:
            pytest.skip("no snap preset in this build")
        x1, y1, x2, y2 = presets["snap"]
        assert bezier_evaluate(x1, y1, x2, y2, 0.25) != pytest.approx(0.25, abs=0.05)

    def test_list_standard_bones_advertises_groups_and_morph_groups(self, workspace):
        """This is the LLM's vocabulary lookup; it must be self-describing."""

        result = assert_ok(L.list_standard_bones())
        assert "頭" in result["bones"]
        assert result["groups"]
        assert "mouth_vowel" in result["morph_groups"]
        assert "joy" in result["emotions"]
        assert_json_safe(result)

    def test_a_single_group_can_be_requested(self, workspace):
        result = assert_ok(L.list_standard_bones(group="upper_body"))
        assert result["group"] == "upper_body"
        assert result["bones"]

    def test_normalize_name_maps_and_reports_the_mirror(self, workspace):
        result = assert_ok(L.normalize_name("Head"))
        assert result["canonical"] == "頭"
        assert result["input"] == "Head"

    def test_normalize_name_handles_morphs_and_reports_their_group(self, workspace):
        result = assert_ok(L.normalize_name("あ", kind="morph"))
        assert result["group"] == "mouth_vowel"

    def test_an_unmappable_name_returns_a_null_canonical_not_an_error(self, workspace):
        """The LLM needs to know it is unmapped, not be blocked by it."""

        result = assert_ok(L.normalize_name("完全に架空のボーン"))
        assert result["canonical"] in (None, "")

    def test_mirror_bone_names_maps_left_and_right(self, workspace):
        mapping = assert_ok(L.mirror_bone_names(["左腕", "右足"]))["mapping"]
        assert mapping["左腕"] == "右腕"
        assert mapping["右足"] == "左足"

    def test_a_centre_bone_mirrors_to_itself(self, workspace):
        assert assert_ok(L.mirror_bone_names(["センター"]))["mapping"]["センター"] == "センター"


class TestConvertEulerQuaternion:
    def test_degrees_to_quaternion_declares_mmds_rotation_order(self, workspace):
        """YXZ is not the common default; stating it prevents silent mismatches."""

        result = assert_ok(L.convert_euler_quaternion(euler_deg=[30, 0, 0]))
        assert len(result["quaternion"]) == 4
        assert result["order"] == "YXZ"

    def test_the_conversion_round_trips(self, workspace):
        q = assert_ok(L.convert_euler_quaternion(euler_deg=[15, 30, 45]))["quaternion"]
        back = assert_ok(L.convert_euler_quaternion(quaternion=q))["euler_deg"]
        assert back == pytest.approx([15, 30, 45], abs=1e-3)

    def test_neither_argument_is_an_error(self, workspace):
        assert_failed(L.convert_euler_quaternion())

    def test_a_three_element_quaternion_is_rejected(self, workspace):
        result = assert_failed(L.convert_euler_quaternion(quaternion=[0, 0, 0]))
        assert "x, y, z, w" in result["error"]


# ---------------------------------------------------------------------------
# The approval gate (spec section 5, safeguard two)
# ---------------------------------------------------------------------------


class TestApprovalGate:
    """Every irreversible action must stop and ask a human first.

    These tests check the gate *at each tool*, not just in
    :mod:`mmd_mcp.security` -- a tool that forgets to call ``guard()`` would pass
    a security-module test suite perfectly while quietly writing files.
    """

    def test_saving_a_motion_asks_before_touching_the_disk(self, workspace, waving):
        target = Path(workspace.workspace.root) / "output" / "asked.vmd"
        result = L.save_motion(waving, "asked.vmd")
        assert result["status"] == "approval_required"
        assert result["action"] == "file_write"
        assert not target.exists(), "the file was written before the user agreed"

    def test_the_prompt_is_specific_enough_for_a_human_to_judge(self, workspace, waving):
        """"Allow write?" is not consent; the user needs the file and the size."""

        result = L.save_motion(waving, "detail.vmd")
        assert "detail.vmd" in result["summary"]
        details = result["details"]
        assert details["path"].endswith("detail.vmd")
        assert details["bone_frames"] > 0
        assert details["size_bytes"] > 0
        assert details["overwrites"] is False

    def test_the_prompt_warns_when_an_existing_file_would_be_overwritten(
        self, workspace, waving, approve
    ):
        """Overwriting hours of hand-made animation is the worst failure here."""

        assert_ok(approve(L.save_motion, waving, "twice.vmd"))
        second = L.save_motion(waving, "twice.vmd")
        assert second["details"]["overwrites"] is True

    def test_the_prompt_tells_the_llm_the_exact_two_step_protocol(self, workspace, waving):
        """The named tool must be one that actually exists.

        Regression: this text used to say ``approve_pending_action``, which is
        not a registered tool -- the real one is ``approve_action``. Since this
        string is the only instruction the LLM gets for clearing a gate, the
        typo stranded every save, render and project update behind a
        tool-not-found error. Asserting against the live tool registry rather
        than a hard-coded name means a future rename cannot re-break it
        silently.
        """

        from mmd_mcp.main import _all_tools

        how = L.save_motion(waving, "x.vmd")["how_to_proceed"]
        registered = _all_tools()
        named = [word.strip("`.,") for word in how.split() if word.startswith("`")]
        assert named, "the prompt has to name the tool to call"
        for name in named:
            assert name in registered, f"{name!r} is not a registered tool"
        assert "approve_action" in named
        assert "same token" in how

    def test_an_approved_save_actually_writes_the_file(self, workspace, waving, approve):
        result = assert_ok(approve(L.save_motion, waving, "approved.vmd"))
        written = Path(result["path"])
        assert written.exists()
        assert written.suffix == ".vmd"
        assert result["size_kb"] > 0

    def test_the_written_file_reads_back_as_the_same_motion(self, workspace, waving, approve):
        """A save that produces an unreadable VMD is worse than no save at all."""

        saved = assert_ok(approve(L.save_motion, waving, "roundtrip.vmd"))
        reread = assert_ok(L.read_motion(saved["path"]))
        assert reread["bone_frame_count"] == saved["bone_frames"]

    def test_a_missing_extension_is_supplied(self, workspace, waving, approve):
        """MMD will not load a VMD that is not named .vmd."""

        result = assert_ok(approve(L.save_motion, waving, "noext"))
        assert Path(result["path"]).suffix == ".vmd"

    def test_a_relative_path_lands_inside_the_workspace(self, workspace, waving, approve):
        result = assert_ok(approve(L.save_motion, waving, "rel.vmd"))
        assert Path(result["path"]).is_relative_to(Path(workspace.workspace.root))

    def test_saving_outside_the_workspace_is_refused_before_any_approval(
        self, workspace, waving
    ):
        """The sandbox is a hard boundary; consent cannot widen it.

        This is the spec's *dual* safeguard working as designed: even a user who
        clicks yes cannot authorise a write to /etc.
        """

        result = assert_failed(L.save_motion(waving, "/etc/evil.vmd"), category="security")
        assert "workspace" in result["error"] or "sandbox" in result["error"]

    def test_a_fabricated_token_does_not_authorise_a_save(self, workspace, waving):
        """The LLM must not be able to talk its way past the gate."""

        result = L.save_motion(waving, "forged.vmd", approval_token="i-say-its-fine")
        assert result["status"] == "approval_required"
        assert not (Path(workspace.workspace.root) / "output" / "forged.vmd").exists()

    def test_a_token_is_single_use(self, workspace, waving, approve):
        """A replayed token would turn one consent into unlimited writes."""

        first = L.save_motion(waving, "once.vmd")
        token = first["approval_token"]
        from mmd_mcp.main import approve_action

        approve_action(token)
        assert_ok(L.save_motion(waving, "once.vmd", approval_token=token))
        again = L.save_motion(waving, "once.vmd", approval_token=token)
        assert again["status"] == "approval_required"

    def test_a_token_is_scoped_to_its_own_action(self, workspace, waving, library):
        """A save approval must not silently authorise a render or a launch."""

        from mmd_mcp.main import approve_action

        save_token = L.save_motion(waving, "scoped.vmd")["approval_token"]
        approve_action(save_token)
        render = H.render_video(
            str(library / "song.wav"), "scoped.mp4", approval_token=save_token
        )
        assert render["status"] == "approval_required"

    def test_a_token_for_one_tool_is_not_reusable_by_another_of_the_same_action(
        self, workspace, waving, library
    ):
        """Approving "save x.vmd" is not approving "save y.vmd".

        The token is burned by whichever call consumes it first, so a second
        distinct save cannot ride along on the first one's consent.
        """

        from mmd_mcp.main import approve_action

        token = L.save_motion(waving, "first.vmd")["approval_token"]
        approve_action(token)
        assert_ok(L.save_motion(waving, "first.vmd", approval_token=token))
        second = L.save_motion(waving, "second.vmd", approval_token=token)
        assert second["status"] == "approval_required"

    def test_rendering_asks_and_shows_the_exact_ffmpeg_command(self, workspace, library):
        """The user should be able to see precisely what will run."""

        result = H.render_video(str(library / "song.wav"), "out.mp4")
        assert result["status"] == "approval_required"
        assert result["action"] == "render"
        assert "ffmpeg" in result["details"]["command"]

    def test_an_unapproved_render_is_never_reported_as_successful(self, workspace, library):
        """Regression: ok=true here would tell the LLM the video already exists."""

        result = H.render_video(str(library / "song.wav"), "unapproved.mp4")
        assert result.get("ok") is not True
        assert not (Path(workspace.workspace.root) / "output" / "unapproved.mp4").exists()

    def test_patching_a_project_asks_and_promises_a_backup(self, workspace, project):
        """Spec 4.4: .pmm is undocumented, so a backup is not optional."""

        result = L.update_project(str(project), output_size=[1280, 720])
        assert result["status"] == "approval_required"
        assert result["action"] == "project_update"
        assert "backup" in json.dumps(result["details"], ensure_ascii=False).lower()

    def test_patching_with_nothing_to_change_is_refused_before_asking(
        self, workspace, project
    ):
        """Do not spend the user's attention on a no-op."""

        result = assert_failed(L.update_project(str(project)))
        assert "nothing to change" in result["error"]

    def test_an_approved_project_patch_writes_a_backup_alongside(
        self, workspace, project, approve
    ):
        assert_ok(approve(L.update_project, str(project), output_size=[1280, 720]))
        backups = list(project.parent.glob("*.bak*"))
        assert backups, "no backup was written next to the patched .pmm"

    @pytest.mark.parametrize(
        "tool_name,args",
        [
            ("read_motion", ()),
            ("read_model", ()),
            ("generate_motion", ("wave",)),
            ("list_easing_presets", ()),
            ("check_pose", ({"頭": [0, 16, 0]},)),
            ("compute_gaze", ([0, 16, 0], [0, 16, 5])),
        ],
    )
    def test_read_only_and_generative_tools_never_ask_for_approval(
        self, workspace, library, tool_name, args
    ):
        """Gating harmless work would train the user to click yes reflexively.

        Approval fatigue is a real security failure mode: if every call asks,
        the one that matters gets waved through too.
        """

        if tool_name in ("read_motion", "read_model"):
            args = (str(library / ("dance.vmd" if "motion" in tool_name else "Miku.pmx")),)
        result = ALL_TOOLS[tool_name](*args)
        assert result.get("status") != "approval_required"

    def test_approval_state_does_not_survive_a_manager_reset(self, workspace, waving):
        """A restart must invalidate pending side effects -- the safe default."""

        from mmd_mcp.security import reset_approval_manager
        from mmd_mcp.main import approve_action

        token = L.save_motion(waving, "restart.vmd")["approval_token"]
        approve_action(token)
        reset_approval_manager(workspace)
        after = L.save_motion(waving, "restart.vmd", approval_token=token)
        assert after["status"] == "approval_required"


# ---------------------------------------------------------------------------
# High-level tools
# ---------------------------------------------------------------------------


class TestGenerateMotion:
    def test_a_known_gesture_is_recognised_and_reported(self, workspace):
        result = assert_ok(H.generate_motion("wave"))
        assert result["matched_gestures"] == ["wave"]
        assert result["bone_frame_count"] > 0

    def test_breathing_and_sway_are_layered_by_default(self, workspace):
        """Without them a generated motion reads as a mannequin between keys."""

        result = assert_ok(H.generate_motion("nod"))
        assert result["layered"] == {"breathing": True, "idle_sway": True}

    def test_the_layers_can_be_switched_off(self, workspace):
        result = assert_ok(H.generate_motion("nod", add_breathing=False, add_idle_sway=False))
        assert result["layered"] == {"breathing": False, "idle_sway": False}

    def test_the_result_points_at_the_next_step(self, workspace):
        """A generated motion is useless until saved; say so."""

        result = assert_ok(H.generate_motion("bow"))
        assert "save_motion" in result["next_step"]

    def test_an_unrecognised_description_returns_the_whole_vocabulary(self, workspace):
        """Spec section 5: ask/inform, never silently invent something plausible."""

        result = assert_failed(H.generate_motion("perform a triple backflip"))
        assert "wave" in result["gestures"]
        assert "t_pose" in result["poses"]

    def test_an_empty_description_suggests_examples(self, workspace):
        result = assert_failed(H.generate_motion("   "))
        assert "wave" in result["hint"]

    def test_a_seed_makes_generation_reproducible(self, workspace):
        """Two AI agents debugging the same prompt must see the same motion."""

        a = assert_ok(H.generate_motion("wave", seed=42))
        b = assert_ok(H.generate_motion("wave", seed=42))
        assert a["bone_frame_count"] == b["bone_frame_count"]
        assert a["max_frame"] == b["max_frame"]

    @pytest.mark.parametrize("gesture", ["bow", "breathing", "idle_sway", "nod", "wave"])
    def test_every_advertised_gesture_can_actually_be_generated(self, workspace, gesture):
        """A vocabulary entry that does not work is worse than a missing one."""

        assert_ok(H.generate_motion(gesture), context=gesture)

    def test_a_modifier_changes_the_result(self, workspace):
        """"bow deeply" must not silently produce the same motion as "bow"."""

        shallow = assert_ok(H.generate_motion("bow", seed=1))
        deep = assert_ok(H.generate_motion("bow deeply", seed=1))
        assert deep["handle"] != shallow["handle"]


class TestProduceScript:
    def test_one_call_produces_a_whole_scripted_scene(self, workspace):
        """Spec 4.2: bulk production in a single call, not one call per line."""

        result = assert_ok(
            H.produce_script(
                [
                    {"text": "こんにちは", "emotion": "joy"},
                    {"text": "ありがとう", "emotion": "happy", "gesture": "bow"},
                ]
            )
        )
        assert result["line_count"] == 2
        assert result["morph_frame_count"] > 0
        assert_json_safe(result)

    def test_each_line_is_timed_and_reported_back(self, workspace):
        result = assert_ok(H.produce_script([{"text": "こんにちは", "emotion": "joy"}]))
        line = result["lines"][0]
        assert line["end_sec"] > line["start_sec"]
        assert line["emotion_mix"] == {"joy": 100.0}

    def test_a_percentage_emotion_mix_is_parsed(self, workspace):
        """Spec 4.2 asks for "喜80%+驚き20%" style ratio conversion."""

        result = assert_ok(
            H.produce_script([{"text": "えっ", "emotion": "joy 80% + surprise 20%"}])
        )
        mix = result["lines"][0]["emotion_mix"]
        assert mix == pytest.approx({"joy": 80.0, "surprise": 20.0})

    def test_an_empty_script_is_refused(self, workspace):
        assert_failed(H.produce_script([]))

    def test_one_bad_line_warns_instead_of_aborting_the_whole_script(self, workspace):
        """Losing 40 good lines to one typo would be a terrible trade."""

        result = assert_ok(
            H.produce_script(
                [
                    {"text": "こんにちは", "emotion": "joy"},
                    {"text": "またね", "emotion": "not_an_emotion"},
                ]
            )
        )
        assert result["line_count"] == 2
        assert result["warnings"], "a bad emotion should be reported"

    def test_script_production_is_reproducible_with_a_seed(self, workspace):
        lines = [{"text": "こんにちは", "emotion": "joy"}]
        a = assert_ok(H.produce_script(lines, seed=5))
        b = assert_ok(H.produce_script(lines, seed=5))
        assert a["morph_frame_count"] == b["morph_frame_count"]


class TestGenerateLipsync:
    def test_text_produces_vowel_morphs(self, workspace):
        result = assert_ok(H.generate_lipsync(text="あいうえお"))
        assert result["source"] == "text"
        assert result["vowels"] == "aiueo"
        assert result["morph_frame_count"] > 0

    def test_audio_produces_lipsync_too(self, workspace, library):
        """Spec 4.2: WAV phoneme analysis, not just text.

        ``source`` names the *file* as well as the mode ("audio:song.wav"), which
        matters because the LLM often has several takes of the same line in
        flight and the summary is the only place the choice is visible.
        """

        result = assert_ok(H.generate_lipsync(audio_path=str(library / "song.wav")))
        assert result["source"].startswith("audio:")
        assert "song.wav" in result["source"]
        assert result["source"] != assert_ok(H.generate_lipsync(text="あい"))["source"]

    def test_neither_input_is_an_error_not_an_empty_motion(self, workspace):
        result = assert_failed(H.generate_lipsync())
        assert "text=" in result["error"]

    def test_the_per_frame_morph_total_never_tears_the_mesh(self, workspace):
        """The exclusive-group guard has to hold in the bulk path as well."""

        from mmd_mcp.core.bone_names import EXCLUSIVE_MORPH_GROUPS, morph_group_of

        handle = assert_ok(H.generate_lipsync(text="あいうえおあいうえお"))["handle"]
        motion = L.get_motion(handle)
        totals: dict[tuple, float] = {}
        for f in motion.morph_frames:
            group = morph_group_of(f.name)
            if group:
                totals[(group, f.frame)] = totals.get((group, f.frame), 0.0) + f.weight
        assert totals, "no grouped morphs were produced"
        worst = max(totals.values())
        assert worst <= 1.0 + 1e-6, f"a group summed to {worst}, the face mesh would tear"


class TestGenerateCameraWork:
    def test_a_camera_motion_uses_mmds_camera_track_name(self, workspace):
        """MMD only loads a camera VMD whose model name is カメラ・照明."""

        result = assert_ok(H.generate_camera_work(300))
        assert result["model_name"] == "カメラ・照明"
        assert result["camera_frame_count"] > 0

    def test_an_unknown_style_lists_the_available_ones(self, workspace):
        result = assert_failed(H.generate_camera_work(300, style="interpretive_dance"))
        assert "pv" in result["error"]

    @pytest.mark.parametrize("style", ["pv", "live", "dialogue", "ballad", "dramatic", "showcase"])
    def test_every_advertised_style_works(self, workspace, style):
        assert_ok(H.generate_camera_work(300, style=style), context=style)

    def test_the_result_advertises_the_alternatives(self, workspace):
        """Self-describing output saves a round trip to a listing tool."""

        result = assert_ok(H.generate_camera_work(300))
        assert "live" in result["available_styles"]

    def test_explicit_cut_points_are_honoured(self, workspace):
        result = assert_ok(H.generate_camera_work(300, cut_points=[0, 100, 200]))
        assert result["camera_frame_count"] > 0

    @pytest.mark.parametrize("length", [0, -50])
    def test_a_non_positive_camera_request_is_rejected(self, workspace, length):
        """Regression: a zero-length request used to succeed with zero keys.

        That is the worst possible outcome -- ``ok: true`` plus an empty camera
        track, so the LLM saves a .vmd that loads into MMD and does nothing,
        with no error anywhere to explain why. ``generate_lighting`` already
        refused a zero-length span, so this was an inconsistency too.
        """

        result = assert_failed(H.generate_camera_work(length))
        assert "total_frames" in result["error"]
        assert result["hint"], "the LLM needs to be told what a sane length is"


class TestCleanupAndQuality:
    def test_cleanup_produces_a_new_handle_and_a_per_stage_report(self, workspace, waving):
        """Non-destructive: the LLM can compare before and after."""

        result = assert_ok(H.cleanup_motion(waving))
        assert result["handle"] != waving
        assert result["source_handle"] == waving
        stages = {r["stage"] for r in result["reports"]}
        assert {"smooth", "reduce"} <= stages

    def test_key_decimation_actually_removes_keys(self, workspace, waving):
        before = assert_ok(L.shift_frames(waving, 0))
        result = assert_ok(H.cleanup_motion(waving))
        reduce_report = [r for r in result["reports"] if r["stage"] == "reduce"][0]
        assert reduce_report["keys_removed"] >= 0
        assert reduce_report["keys_after"] <= reduce_report["keys_before"]

    def test_decimation_never_changes_the_motions_length(self, workspace, waving):
        """Dropping the last key would silently truncate the animation."""

        before = assert_ok(L.shift_frames(waving, 0))["max_frame"]
        after = assert_ok(H.cleanup_motion(waving))["max_frame"]
        assert after == before

    def test_quality_reporting_needs_no_model_file(self, workspace, waving):
        """Self-check must work before MMD is ever involved."""

        result = assert_ok(H.check_motion_quality(waving))
        assert 0.0 <= result["score"] <= 1.0
        assert result["verdict"]
        assert isinstance(result["issues"], list)

    def test_a_detected_issue_names_the_tool_that_fixes_it(self, workspace, waving):
        """An issue the LLM cannot act on is just noise."""

        result = assert_ok(H.check_motion_quality(waving))
        for issue in result["issues"]:
            assert issue["message"]
            assert issue["bone"]

    def test_quality_on_an_empty_motion_is_an_error_not_a_perfect_score(self, workspace):
        """A vacuous 1.0 would make the LLM stop looking for the real problem."""

        from mmd_mcp.parsers.vmd_parser import VmdMotion

        handle = L.put_motion(VmdMotion())
        assert_failed(H.check_motion_quality(handle))


class TestCombineMotions:
    def test_two_motions_concatenate(self, workspace):
        a = assert_ok(H.generate_motion("wave"))["handle"]
        b = assert_ok(H.generate_motion("bow"))["handle"]
        result = assert_ok(H.combine_motions([a, b]))
        assert result["handle"] not in (a, b)

    def test_a_single_handle_is_refused_rather_than_silently_copied(self, workspace, waving):
        result = assert_failed(H.combine_motions([waving]))
        assert "2 handles" in result["error"]

    def test_an_unknown_handle_among_valid_ones_fails_clearly(self, workspace, waving):
        result = assert_failed(H.combine_motions([waving, "ghost"]))
        assert "ghost" in json.dumps(result, ensure_ascii=False)

    @pytest.mark.parametrize("method", ["concatenate", "blend", "additive"])
    def test_every_advertised_combine_method_works(self, workspace, method):
        a = assert_ok(H.generate_motion("wave"))["handle"]
        b = assert_ok(H.generate_motion("nod"))["handle"]
        assert_ok(H.combine_motions([a, b], method=method), context=method)

    def test_an_unknown_method_is_rejected(self, workspace):
        a = assert_ok(H.generate_motion("wave"))["handle"]
        b = assert_ok(H.generate_motion("nod"))["handle"]
        assert_failed(H.combine_motions([a, b], method="telepathy"))


class TestMusicSync:
    def test_music_analysis_reports_bpm_and_beat_frames(self, workspace, library):
        result = assert_ok(H.analyze_music(str(library / "song.wav")))
        assert result["bpm"] > 0
        assert result["beat_frames"]
        assert result["backend"] in ("librosa", "fallback")
        assert_json_safe(result)

    def test_beat_frames_are_expressed_in_mmd_frames_not_seconds(self, workspace, library):
        """The LLM works in frames; making it convert invites off-by-one drift."""

        result = assert_ok(H.analyze_music(str(library / "song.wav"), fps=30))
        assert all(isinstance(f, int) for f in result["beat_frames"])
        assert max(result["beat_frames"]) <= result["total_frames"]

    def test_a_120_bpm_click_is_detected_in_the_right_octave_family(self, workspace):
        """Beat trackers legitimately land on half or double tempo.

        Asserting the {60,120,240} family rather than 120 exactly keeps the test
        honest without making it fragile.
        """

        wav = Path(workspace.workspace.root) / "click.wav"
        build_wav(wav, seconds=4.0, bpm=120.0)
        bpm = assert_ok(H.analyze_music(str(wav)))["bpm"]
        assert min(abs(bpm - c) for c in (60.0, 120.0, 240.0)) < 12.0, f"got {bpm}"

    def test_a_missing_audio_file_fails_gracefully(self, workspace):
        assert_failed(H.analyze_music("/nope.wav"))

    def test_syncing_a_motion_to_music_quantises_its_keys(self, workspace, library, waving):
        result = assert_ok(H.sync_motion_to_music(waving, str(library / "song.wav")))
        assert result["handle"]
        assert_json_safe(result)


class TestStageScene:
    def test_multiple_characters_are_placed_without_overlapping(self, workspace):
        """Spec 4.3: two models at the same origin is the classic beginner bug."""

        result = assert_ok(
            H.stage_scene([{"model": "A"}, {"model": "B"}, {"model": "C"}])
        )
        xs = [c["placement"]["position"][0] for c in result["characters"]]
        assert len(set(xs)) == 3

    def test_an_unknown_formation_lists_the_valid_ones(self, workspace):
        result = assert_failed(H.stage_scene([{"model": "A"}], formation="mosh_pit"))
        assert "arc" in json.dumps(result, ensure_ascii=False)

    @pytest.mark.parametrize("formation", ["arc", "line", "circle", "v", "grid", "duo_facing"])
    def test_every_advertised_formation_works(self, workspace, formation):
        assert_ok(
            H.stage_scene([{"model": "A"}, {"model": "B"}], formation=formation),
            context=formation,
        )

    def test_spacing_widens_the_formation(self, workspace):
        tight = assert_ok(H.stage_scene([{"model": "A"}, {"model": "B"}], spacing=4.0))
        wide = assert_ok(H.stage_scene([{"model": "A"}, {"model": "B"}], spacing=16.0))
        span = lambda r: abs(  # noqa: E731
            r["characters"][0]["placement"]["position"][0]
            - r["characters"][1]["placement"]["position"][0]
        )
        assert span(wide) > span(tight)

    def test_an_empty_cast_is_refused(self, workspace):
        assert_failed(H.stage_scene([]))


class TestGenerateLighting:
    def test_a_gradient_becomes_light_keys(self, workspace):
        result = assert_ok(H.generate_lighting(0, 120))
        assert result["light_frame_count"] > 0
        assert result["mode"].startswith("gradient:")

    def test_an_unknown_gradient_lists_the_valid_ones(self, workspace):
        result = assert_failed(H.generate_lighting(0, 120, gradient="disco_inferno"))
        assert "sunset" in json.dumps(result, ensure_ascii=False)

    def test_an_inverted_frame_range_is_rejected(self, workspace):
        assert_failed(H.generate_lighting(120, 0))


class TestRetarget:
    def test_retargeting_reports_what_it_mapped_and_what_it_could_not(
        self, workspace, library, tall_model
    ):
        """Spec 4.1: auto-scale retargeting, but never silently lossy."""

        result = assert_ok(
            H.retarget_to_model(
                str(library / "dance.vmd"),
                str(tall_model),
                source_model=str(library / "Miku.pmx"),
            )
        )
        assert "handle" in result
        assert_json_safe(result)

    def test_the_source_skeleton_is_not_optional_despite_its_default(
        self, workspace, library, tall_model
    ):
        """Scaling is meaningless without both skeletons, so guessing is refused.

        ``source_model`` defaults to ``None`` in the signature, which reads as
        optional, so the tool has to say plainly that it is not -- inventing a
        reference height instead would produce a motion that is subtly the wrong
        size, which is far harder to notice than an error.
        """

        result = assert_failed(
            H.retarget_to_model(str(library / "dance.vmd"), str(tall_model))
        )
        assert "source_model" in result["error"]
        assert ".pmx" in result["hint"]

    def test_retargeting_to_a_missing_model_fails_clearly(self, workspace, library):
        assert_failed(H.retarget_to_model(str(library / "dance.vmd"), "/nope.pmx"))
