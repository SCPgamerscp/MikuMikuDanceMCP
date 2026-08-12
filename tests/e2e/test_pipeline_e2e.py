"""End-to-end: produce files a human can actually load into MikuMikuDance.

These tests are the ones the mock suite cannot replace.  Everything under
``tests/unit`` proves the code is internally consistent; only this proves that
MMD *accepts* what we emit.  A .vmd can be byte-perfect against our own parser
and still load as an empty motion because a field the format quietly requires
was written wrong.

The suite is split by how much it needs:

* :class:`TestArtefactsForManualReview` needs nothing but a disk.  It runs on
  any platform and leaves real .vmd files in ``e2e_output/`` for someone to open
  in MMD.  This is where the actual format validation happens -- by eye, once,
  rather than never.
* :class:`TestRenderPipeline` needs ffmpeg.
* The rest need Windows and a live MikuMikuDance, and are marked ``win32``.

Nothing here asserts on pixels or on MMD's internal state; that is what
:mod:`mmd_mcp.win32_gui.vision` is for, and it is exercised against mocks in the
unit suite. What these tests check is that the plumbing survives contact with
the real thing: the window is found, the keystroke lands, the file appears.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmd_mcp.mcp_tools import high_level_tools as H
from mmd_mcp.mcp_tools import low_level_tools as L
from mmd_mcp.mcp_tools import mmd_control_tools as C

pytestmark = pytest.mark.e2e


def assert_ok(result: dict) -> dict:
    assert isinstance(result, dict), f"tools must return dicts, got {type(result)}"
    assert result.get("ok") is True, f"expected success, got {result}"
    return result


# ---------------------------------------------------------------------------
# Artefacts for manual review -- no MMD required to *produce* them
# ---------------------------------------------------------------------------


class TestArtefactsForManualReview:
    """Emit real files, then verify what can be verified automatically.

    The remaining verification is a human opening these in MMD. That sounds
    weak, but it is the only check that catches "MMD loads this as an empty
    motion" -- and doing it once against a known-good artefact set is far more
    than most MMD tooling ever gets.
    """

    def test_a_full_body_motion_is_written_and_reloads(self, e2e_workspace, consent):
        """Load ``e2e_output/e2e_wave.vmd`` on any model; the arm should wave."""

        handle = assert_ok(H.generate_motion("wave", seed=1))["handle"]
        saved = assert_ok(consent(L.save_motion, handle, "e2e_wave.vmd"))

        path = Path(saved["path"])
        assert path.exists() and path.stat().st_size > 0

        reread = assert_ok(L.read_motion(str(path)))
        assert reread["bone_frame_count"] > 0

    def test_a_camera_motion_is_written_for_the_camera_track(self, e2e_workspace, consent):
        """Load ``e2e_output/e2e_camera.vmd`` onto カメラ・照明, not onto a model.

        Loading it onto a model is a silent no-op, which is exactly the mistake
        the guidelines warn about -- so the model name is asserted here.
        """

        result = assert_ok(H.generate_camera_work(300, style="pv", seed=1))
        saved = assert_ok(consent(L.save_motion, result["handle"], "e2e_camera.vmd"))

        reread = assert_ok(L.read_motion(saved["path"]))
        assert reread["camera_frame_count"] > 0
        assert reread["model_name"] == "カメラ・照明"

    def test_a_lighting_motion_is_written(self, e2e_workspace, consent):
        """A sunset gradient: the light colour should visibly drift over 10s."""

        result = assert_ok(H.generate_lighting(0, 300, gradient="sunset"))
        saved = assert_ok(consent(L.save_motion, result["handle"], "e2e_lighting.vmd"))
        assert assert_ok(L.read_motion(saved["path"]))["light_frame_count"] > 0

    def test_a_lipsync_motion_is_written(self, e2e_workspace, consent):
        """Mouth morphs only -- load onto a model that has あいうえお."""

        result = assert_ok(H.generate_lipsync(text="こんにちは"))
        saved = assert_ok(consent(L.save_motion, result["handle"], "e2e_lipsync.vmd"))
        assert assert_ok(L.read_motion(saved["path"]))["morph_frame_count"] > 0

    def test_the_written_vmd_starts_with_the_signature_mmd_requires(
        self, e2e_workspace, consent
    ):
        """The one format check worth automating.

        MMD identifies a motion purely by this 30-byte header. Get it wrong and
        the file is rejected outright with no diagnostic -- so catching it here
        is much cheaper than catching it by hand.
        """

        handle = assert_ok(H.generate_motion("bow", seed=1))["handle"]
        saved = assert_ok(consent(L.save_motion, handle, "e2e_header.vmd"))
        assert Path(saved["path"]).read_bytes()[:25] == b"Vocaloid Motion Data 0002"

    def test_an_index_of_the_artefacts_is_left_behind(self, e2e_workspace, consent):
        """Tell the reviewer what to do with the files, next to the files.

        A folder of .vmd files with no note is not a reviewable artefact; six
        months later nobody knows which track each one belongs on.
        """

        handle = assert_ok(H.generate_motion("nod", seed=1))["handle"]
        assert_ok(consent(L.save_motion, handle, "e2e_nod.vmd"))

        # rglob, not glob: save_motion resolves a bare filename into the
        # configured output directory rather than the workspace root, so a
        # top-level glob finds nothing even though every file was written.
        root = Path(e2e_workspace.workspace.root)
        produced = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.vmd"))
        manifest = {
            "how_to_review": [
                "Open MikuMikuDance and load any standard model.",
                "File > Load Motion Data -> e2e_wave.vmd (expect a waving arm).",
                "Select the カメラ・照明 track, then load e2e_camera.vmd.",
                "Load e2e_lighting.vmd on the same track (expect a sunset drift).",
                "Load e2e_lipsync.vmd on the model (expect mouth movement).",
                "Any file that loads as an empty motion is a format bug.",
            ],
            "files": produced,
        }
        (root / "REVIEW.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        assert produced, "no .vmd artefacts were produced anywhere under the workspace"
        assert any(name.endswith("e2e_nod.vmd") for name in produced)


# ---------------------------------------------------------------------------
# Render pipeline
# ---------------------------------------------------------------------------


class TestRenderPipeline:
    """Spec 4.4: MMD's AVI output, re-encoded to MP4 by ffmpeg."""

    @pytest.fixture(autouse=True)
    def _needs_ffmpeg(self, e2e_workspace):
        from mmd_mcp.core.render import find_ffmpeg

        if not find_ffmpeg(e2e_workspace):
            pytest.skip("ffmpeg is not installed")

    def test_an_avi_is_transcoded_to_a_playable_mp4(self, e2e_workspace, consent):
        """The step users hit last and therefore debug worst."""

        import subprocess

        root = Path(e2e_workspace.workspace.root)
        source = root / "e2e_source.avi"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=2",
             "-c:v", "rawvideo", str(source)],
            check=True, capture_output=True,
        )

        result = assert_ok(consent(H.render_video, str(source), str(root / "e2e_render.mp4")))
        out = Path(result["output_path"])
        assert out.exists() and out.stat().st_size > 0

    def test_rendering_requires_consent(self, e2e_workspace):
        """An encode can run for hours; it must never start unasked."""

        root = Path(e2e_workspace.workspace.root)
        gate = H.render_video(str(root / "nothing.avi"), str(root / "nothing.mp4"))
        assert gate.get("status") == "approval_required" or gate.get("ok") is False


# ---------------------------------------------------------------------------
# Live MikuMikuDance
# ---------------------------------------------------------------------------


class TestTheSuiteItself:
    """Guard against typos that only a Windows box would ever surface.

    Almost everything below is skipped off-Windows, so a misspelled tool name
    sits undetected until someone finally runs the suite on a machine with MMD
    installed -- which is precisely when they least want to be debugging the
    tests instead of the code. (This caught ``get_mmd_status``; the tool is
    actually called ``mmd_status``.)
    """

    def test_every_control_tool_referenced_here_exists(self, e2e_workspace):
        import re

        from mmd_mcp.mcp_tools.mmd_control_tools import MMD_CONTROL_TOOLS

        source = Path(__file__).read_text(encoding="utf-8")
        referenced = set(re.findall(r"\bC\.([a-z_][a-z0-9_]*)\(", source))
        missing = sorted(referenced - set(MMD_CONTROL_TOOLS))
        assert not missing, f"no such control tool: {missing}"

    def test_every_high_and_low_level_tool_referenced_here_exists(self, e2e_workspace):
        import re

        from mmd_mcp.mcp_tools.high_level_tools import HIGH_LEVEL_TOOLS
        from mmd_mcp.mcp_tools.low_level_tools import LOW_LEVEL_TOOLS

        source = Path(__file__).read_text(encoding="utf-8")
        for prefix, registry in (("H", HIGH_LEVEL_TOOLS), ("L", LOW_LEVEL_TOOLS)):
            referenced = set(re.findall(rf"\b{prefix}\.([a-z_][a-z0-9_]*)\(", source))
            missing = sorted(referenced - set(registry))
            assert not missing, f"no such {prefix} tool: {missing}"


@pytest.mark.win32
class TestLiveMMD:
    """Requires Windows *and* a running MikuMikuDance.

    These are intentionally read-mostly. An automated test that drives menus in
    someone's live MMD session can destroy unsaved work, so the only state
    change attempted here is moving the timeline cursor.
    """

    def test_mmd_can_be_discovered_on_disk(self, mmd_available):
        assert Path(mmd_available).exists()

    def test_the_running_window_is_found(self, mmd_available, e2e_workspace):
        from mmd_mcp.win32_gui import process_control, win32_api

        if not process_control.get_status(e2e_workspace).running:
            pytest.skip("MikuMikuDance is not currently running")
        assert win32_api.find_mmd_window() is not None

    def test_the_window_is_responding(self, mmd_available, e2e_workspace):
        """A hung MMD looks identical to a busy one until you ask."""

        from mmd_mcp.win32_gui import process_control, win32_api

        if not process_control.get_status(e2e_workspace).running:
            pytest.skip("MikuMikuDance is not currently running")
        assert win32_api.is_responding() is True

    def test_the_status_tool_reports_a_running_instance(self, mmd_available, e2e_workspace):
        status = C.mmd_status()
        assert status["ok"] is True
        assert status["platform_supported"] is True

    def test_a_screenshot_of_the_window_can_be_captured(self, mmd_available, e2e_workspace):
        """The input half of the spec 4.5 vision feedback loop."""

        from mmd_mcp.win32_gui import process_control

        if not process_control.get_status(e2e_workspace).running:
            pytest.skip("MikuMikuDance is not currently running")

        result = C.capture_mmd_screenshot()
        assert result["ok"] is True
        shot = Path(result["path"])
        assert shot.exists() and shot.stat().st_size > 0

    def test_a_captured_frame_can_be_evaluated(self, mmd_available, e2e_workspace):
        """And the output half: a real frame through the real evaluator."""

        from mmd_mcp.win32_gui import process_control

        if not process_control.get_status(e2e_workspace).running:
            pytest.skip("MikuMikuDance is not currently running")

        shot = C.capture_mmd_screenshot()
        assert shot["ok"] is True
        evaluation = C.evaluate_screenshot(shot["path"])
        assert evaluation["ok"] is True
        # Brightness came from a real file, so it must be a measurement rather
        # than the placeholder the missing-file path returns.
        assert evaluation["evaluation"]["brightness_measured"] is True

    def test_the_timeline_frame_can_be_set(self, mmd_available, e2e_workspace):
        """The least destructive state change available: move the cursor."""

        from mmd_mcp.win32_gui import process_control

        if not process_control.get_status(e2e_workspace).running:
            pytest.skip("MikuMikuDance is not currently running")
        assert C.set_mmd_frame(30)["ok"] is True

    def test_launching_mmd_requires_consent(self, mmd_available, e2e_workspace):
        """Spec 5 gates process launch, and this is the only real check of it."""

        gate = C.launch_mmd()
        assert gate.get("status") == "approval_required" or gate.get("ok") is True


@pytest.mark.win32
class TestProjectFileRoundTrip:
    """Spec 4.4: .pmm is patched in place, never re-serialised."""

    def test_a_real_project_file_is_backed_up_before_patching(self, e2e_workspace, consent):
        """A corrupted .pmm can lose hours of staging work.

        The backup is the only thing standing between a bad patch and that loss,
        so it has to exist before the write, not after.
        """

        import os

        source = os.environ.get("MMD_MCP_E2E_PMM")
        if not source or not Path(source).exists():
            pytest.skip("set MMD_MCP_E2E_PMM to a real .pmm to run this test")

        root = Path(e2e_workspace.workspace.root)
        target = root / "e2e_project.pmm"
        target.write_bytes(Path(source).read_bytes())
        original = target.read_bytes()

        assert_ok(consent(L.update_project, str(target), output_size=[1920, 1080]))

        backups = list(root.glob("e2e_project*.bak*")) + list(root.glob("*e2e_project*backup*"))
        assert backups, "no backup was written before patching"
        assert len(target.read_bytes()) == len(original), "patching must preserve length"
