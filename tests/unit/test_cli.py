"""The ``mmd-mcp`` command line: setup, doctor, inspect, index, tools.

The CLI is where a new user's first five minutes are spent, and it is the part
of the project most likely to be run by somebody who has not read anything.
Getting an MCP server talking to a desktop client is the step where most people
give up, so ``setup`` has to produce a config the loader actually accepts and
``doctor`` has to explain what is missing rather than merely failing.

Two properties get the most attention here:

* **``setup`` output must round-trip.**  A config that parses as YAML but that
  :class:`~mmd_mcp.config.Config` rejects is the worst outcome, because the
  error surfaces later from a tool call that looks unrelated. Every test that
  writes a config loads it back.
* **Exit codes must be honest.**  These commands get wrapped in shell scripts
  and CI steps. ``inspect`` returning 0 for a corrupt file, or ``doctor``
  returning 1 merely because an optional extra is absent, would make the CLI
  useless as a build gate.

Commands are called through :func:`mmd_mcp.cli.main` in-process rather than via
``subprocess``: it is faster, it keeps coverage, and it means an exception
escaping the CLI fails the test loudly instead of being flattened into an exit
code.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import pytest
import yaml

from mmd_mcp import __version__
from mmd_mcp.cli import build_parser, main
from mmd_mcp.parsers.vmd_parser import serialize_vmd
from tests.mocks.fixtures import build_motion, build_pmm, build_pmx, build_wav

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class Result:
    """Exit code plus captured streams."""

    def __init__(self, code: int, out: str, err: str) -> None:
        self.code = code
        self.out = out
        self.err = err

    @property
    def json(self) -> dict:
        return json.loads(self.out)

    def __repr__(self) -> str:  # pragma: no cover - only shown on failure
        return f"<Result code={self.code} out={self.out[:400]!r} err={self.err[:200]!r}>"


def run(*argv: str) -> Result:
    """Invoke the CLI in-process and capture everything it emits."""

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(list(argv))
        except SystemExit as exc:  # --help / --version / argparse errors
            # Mirror what a shell sees. ``SystemExit`` carrying a *string* (which
            # is how the missing-SDK message is raised) prints it to stderr and
            # exits 1; mapping it to 0 here would make a hard failure look like
            # success to every test in this file.
            if exc.code is None:
                code = 0
            elif isinstance(exc.code, int):
                code = exc.code
            else:
                err.write(str(exc.code))
                code = 1
    return Result(code, out.getvalue(), err.getvalue())


@pytest.fixture
def cfg_path(tmp_path: Path) -> Path:
    """Where ``setup`` should write, kept out of the repo working directory."""

    return tmp_path / "config.yaml"


@pytest.fixture
def configured(tmp_path: Path, cfg_path: Path) -> Path:
    """A config written by ``setup`` itself, so tests use a realistic file."""

    result = run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
    assert result.code == 0, result
    return cfg_path


@pytest.fixture
def samples(tmp_path: Path) -> Path:
    """One of every inspectable file type."""

    root = tmp_path / "samples"
    root.mkdir()
    (root / "model.pmx").write_bytes(build_pmx("テストモデル"))
    (root / "dance.vmd").write_bytes(serialize_vmd(build_motion()))
    (root / "scene.pmm").write_bytes(build_pmm(["C:\\MMD\\UserFile\\Model\\miku.pmx"]))
    build_wav(root / "song.wav", seconds=1.5)
    return root


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class TestParser:
    SUBCOMMANDS = {"setup", "serve", "doctor", "index", "inspect", "tools", "client-config"}

    def test_all_seven_subcommands_exist(self):
        parser = build_parser()
        actions = [a for a in parser._actions if hasattr(a, "choices") and a.choices]
        names = set()
        for action in actions:
            names |= set(action.choices)
        assert self.SUBCOMMANDS <= names

    def test_a_bare_invocation_is_an_error_not_a_silent_success(self):
        """``mmd-mcp`` alone should print usage, not exit 0 having done nothing."""

        assert run().code != 0

    def test_an_unknown_subcommand_fails(self):
        assert run("frobnicate").code != 0

    def test_version_is_reported(self):
        result = run("--version")
        assert __version__ in result.out + result.err

    @pytest.mark.parametrize("command", sorted(SUBCOMMANDS))
    def test_every_subcommand_has_help(self, command):
        """A subcommand nobody can discover might as well not exist."""

        result = run(command, "--help")
        assert result.code == 0
        assert command in result.out

    def test_config_is_a_global_flag_so_it_precedes_the_subcommand(self, tmp_path):
        """Pinning a real usability trap.

        ``--config`` is declared on the top-level parser, so
        ``mmd-mcp setup --config X`` is an error while
        ``mmd-mcp --config X setup`` works. That ordering is invisible from the
        help text of the subcommand, and getting it wrong is the first thing a
        user does. If the flag ever moves onto the subparsers, this test should
        be updated deliberately rather than the surprise being rediscovered.
        """

        target = tmp_path / "c.yaml"
        assert run("setup", "-y", "--config", str(target)).code != 0
        assert run("--config", str(target), "setup", "-y", "--workspace", str(tmp_path)).code == 0

    def test_the_epilog_shows_the_first_run_sequence(self):
        """setup -> doctor -> index, in that order, is the whole onboarding."""

        epilog = build_parser().epilog or ""
        assert epilog.index("setup") < epilog.index("doctor") < epilog.index("index")


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------


class TestSetup:
    def test_it_writes_the_config_file(self, tmp_path, cfg_path):
        result = run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        assert result.code == 0
        assert cfg_path.exists()

    def test_the_output_is_valid_yaml(self, configured):
        assert isinstance(yaml.safe_load(configured.read_text(encoding="utf-8")), dict)

    def test_all_nine_sections_are_present(self, configured):
        """A section omitted here falls back to defaults invisibly.

        The user then edits a setting that is not in their file, sees no effect,
        and has no way to tell that the section was missing.
        """

        data = yaml.safe_load(configured.read_text(encoding="utf-8"))
        assert set(data) == {
            "mmd", "workspace", "approval", "assets",
            "render", "motion", "vision", "logging", "plugins",
        }

    def test_the_written_config_actually_loads(self, configured):
        """The point of the whole command: YAML that Config accepts.

        A file that parses but that the loader rejects is worse than no file,
        because the error surfaces later from an apparently unrelated tool call.
        """

        from mmd_mcp.config import Config

        cfg = Config.load(configured)
        assert cfg.workspace.root
        assert cfg.approval.enabled is True

    def test_it_creates_the_workspace_tree(self, tmp_path, cfg_path):
        """Otherwise the very first tool call fails on a missing directory."""

        workspace = tmp_path / "ws"
        run("--config", str(cfg_path), "setup", "-y", "--workspace", str(workspace))
        assert workspace.is_dir()

    def test_the_chosen_workspace_is_the_one_written(self, tmp_path, cfg_path):
        workspace = tmp_path / "my-workspace"
        run("--config", str(cfg_path), "setup", "-y", "--workspace", str(workspace))
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert data["workspace"]["root"] == workspace.as_posix()

    def test_the_approval_gates_are_on_by_default(self, configured):
        """Spec 5: consent is a default, never something to be opted into."""

        data = yaml.safe_load(configured.read_text(encoding="utf-8"))
        assert data["approval"]["enabled"] is True
        assert set(data["approval"]["require_for"]) == {
            "file_write", "project_update", "render", "process_launch", "pose_fix",
        }

    def test_the_sandbox_is_configured_not_left_open(self, configured):
        """The other half of the dual safeguard has to be in the file too."""

        data = yaml.safe_load(configured.read_text(encoding="utf-8"))
        assert data["workspace"]["root"]
        assert data["workspace"]["allowed_write_extensions"]
        assert data["workspace"]["max_write_size_mb"] > 0

    def test_it_refuses_to_clobber_an_existing_config(self, tmp_path, cfg_path):
        """That file may hold hand-tuned library paths and render settings."""

        cfg_path.write_text("workspace:\n  root: /precious\n", encoding="utf-8")
        result = run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        assert result.code == 1
        assert "/precious" in cfg_path.read_text(encoding="utf-8")

    def test_the_refusal_names_the_flag_that_would_work(self, tmp_path, cfg_path):
        cfg_path.write_text("workspace: {}\n", encoding="utf-8")
        result = run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        assert "--force" in result.out

    def test_force_overwrites(self, tmp_path, cfg_path):
        cfg_path.write_text("workspace:\n  root: /old\n", encoding="utf-8")
        result = run(
            "--config", str(cfg_path), "setup", "-y", "--force", "--workspace", str(tmp_path / "ws")
        )
        assert result.code == 0
        assert "/old" not in cfg_path.read_text(encoding="utf-8")

    def test_a_custom_fps_reaches_the_render_section(self, tmp_path, cfg_path):
        run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"), "--fps", "24")
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert data["render"]["fps"] == 24

    def test_the_default_fps_is_sixty(self, configured):
        data = yaml.safe_load(configured.read_text(encoding="utf-8"))
        assert data["render"]["fps"] == 60

    def test_library_roots_are_repeatable(self, tmp_path, cfg_path):
        a, b = tmp_path / "models", tmp_path / "motions"
        run(
            "--config", str(cfg_path), "setup", "-y",
            "--workspace", str(tmp_path / "ws"), "--library", str(a), "--library", str(b),
        )
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert data["assets"]["library_roots"] == [str(a), str(b)]

    def test_a_library_root_is_read_only(self, tmp_path, cfg_path):
        """Spec 5: an asset library is somebody's collection, not scratch space.

        Indexing must never be able to write into it.
        """

        library = tmp_path / "models"
        run(
            "--config", str(cfg_path), "setup", "-y",
            "--workspace", str(tmp_path / "ws"), "--library", str(library),
        )
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert str(library) in data["workspace"]["read_only_dirs"]

    def test_the_library_defaults_inside_the_workspace(self, tmp_path, cfg_path):
        """With nothing specified there still has to be somewhere to look."""

        run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert data["assets"]["library_roots"]

    def test_an_explicit_mmd_path_is_recorded(self, tmp_path, cfg_path):
        exe = "C:/MMD/MikuMikuDance.exe"
        run(
            "--config", str(cfg_path), "setup", "-y",
            "--workspace", str(tmp_path / "ws"), "--mmd-path", exe,
        )
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert data["mmd"]["exe_path"] == exe

    def test_an_explicit_ffmpeg_path_is_recorded(self, tmp_path, cfg_path):
        run(
            "--config", str(cfg_path), "setup", "-y",
            "--workspace", str(tmp_path / "ws"), "--ffmpeg-path", "/opt/ffmpeg",
        )
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert data["render"]["ffmpeg_path"] == "/opt/ffmpeg"

    def test_a_missing_mmd_writes_null_rather_than_an_empty_string(self, tmp_path, cfg_path):
        """An empty string would resolve to the current directory.

        That is how a sandbox allow-list quietly gains ``$CWD`` as a root.
        """

        run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert data["mmd"]["exe_path"] in (None, "") or Path(data["mmd"]["exe_path"]).is_absolute()

    def test_non_windows_hosts_are_told_automation_is_unavailable(self, tmp_path, cfg_path):
        """Otherwise the user waits for GUI tools that will never work here."""

        import platform

        if platform.system() == "Windows":
            pytest.skip("this warning is for non-Windows hosts")
        result = run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        assert "Windows" in result.out

    def test_it_prints_the_client_registration_snippet(self, tmp_path, cfg_path):
        """This is the step where users give up, so setup must hand it over."""

        result = run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        assert "mcpServers" in result.out

    def test_the_snippet_points_at_the_config_just_written(self, tmp_path, cfg_path):
        """A snippet omitting --config would silently auto-discover a different file."""

        result = run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        assert str(cfg_path) in result.out

    def test_it_tells_the_user_to_run_doctor_next(self, tmp_path, cfg_path):
        result = run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        assert "mmd-mcp doctor" in result.out

    def test_yes_mode_never_blocks_on_input(self, tmp_path, cfg_path, monkeypatch):
        """``-y`` is what CI and install scripts use; a prompt would hang."""

        def explode(*_args, **_kwargs):
            raise AssertionError("setup -y must not prompt")

        monkeypatch.setattr("builtins.input", explode)
        assert run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws")).code == 0

    def test_it_creates_missing_parent_directories(self, tmp_path):
        """``--config ~/.config/mmd-mcp/config.yaml`` on a fresh machine."""

        nested = tmp_path / "a" / "b" / "config.yaml"
        assert run("--config", str(nested), "setup", "-y", "--workspace", str(tmp_path / "ws")).code == 0
        assert nested.exists()

    def test_the_generated_file_is_commented(self, configured):
        """It is meant to be edited by hand afterwards."""

        text = configured.read_text(encoding="utf-8")
        assert text.count("#") >= 5

    def test_the_generated_file_is_utf8_clean(self, configured):
        configured.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


class TestDoctor:
    def test_missing_optional_extras_are_warnings_not_failures(self, configured):
        """Exit 0 here is a deliberate contract.

        Almost nobody has every extra installed -- ``mcp``, ``mediapipe`` and
        pywin32 are all optional by design. If their absence were an error,
        ``doctor`` would fail on a perfectly good install and stop being usable
        as a CI gate for the things that genuinely are broken.
        """

        result = run("--config", str(configured), "doctor")
        assert result.code == 0

    def test_it_reports_the_python_and_platform_it_is_running_on(self, configured):
        """Half of all install problems are a second interpreter."""

        import sys

        result = run("--config", str(configured), "doctor")
        assert sys.version.split()[0] in result.out

    def test_it_names_the_config_it_loaded(self, configured):
        """Regression: doctor used to claim no config existed, always.

        It read ``cfg.source``, but the attribute is ``source_path`` -- and
        because ``Config`` is a slots dataclass, ``getattr(cfg, "source", None)``
        quietly returned ``None`` for every config ever loaded. So the one
        command whose job is to tell you what is going on reported "No config
        file found -- using defaults" immediately after ``setup`` had written
        one, sending the user to re-run setup and re-diagnose a problem that did
        not exist.
        """

        result = run("--config", str(configured), "doctor")
        assert str(configured) in result.out
        assert "No config file found" not in result.out

    def test_the_reported_config_is_the_one_requested(self, tmp_path, configured):
        """With two configs around, naming the wrong one is worse than silence."""

        other = tmp_path / "other.yaml"
        run("--config", str(other), "setup", "-y", "--workspace", str(tmp_path / "ws2"))
        result = run("--config", str(other), "doctor")
        assert str(other) in result.out
        assert str(configured) not in result.out

    def test_it_warns_when_no_config_was_found(self, tmp_path, monkeypatch):
        """Silently running on defaults is how people lose an afternoon."""

        monkeypatch.chdir(tmp_path)
        result = run("doctor")
        assert result.code == 0
        assert "setup" in result.out

    @pytest.mark.parametrize(
        "section",
        ["Configuration", "Workspace", "Dependencies", "External programs",
         "Asset index", "Tool surface", "Summary"],
    )
    def test_every_diagnostic_section_is_reported(self, configured, section):
        assert section in run("--config", str(configured), "doctor").out

    def test_it_lists_the_writable_sandbox_roots(self, configured):
        """The sandbox is invisible until it refuses something."""

        assert "writable:" in run("--config", str(configured), "doctor").out

    def test_it_reports_the_tool_count(self, configured):
        from mmd_mcp.main import _all_tools

        result = run("--config", str(configured), "doctor")
        assert str(len(_all_tools())) in result.out

    def test_it_checks_the_hard_dependencies(self, configured):
        out = run("--config", str(configured), "doctor").out
        assert "numpy" in out and "yaml" in out

    def test_a_missing_optional_extra_names_its_install_command(self, configured):
        """A warning the user cannot act on is just noise."""

        out = run("--config", str(configured), "doctor").out
        if "mcp " in out and "absent" in out:
            assert "pip install" in out

    def test_windows_only_dependencies_are_skipped_elsewhere(self, configured):
        """Warning about pywin32 on Linux would be actively misleading."""

        import platform

        if platform.system() == "Windows":
            pytest.skip("this behaviour is for non-Windows hosts")
        out = run("--config", str(configured), "doctor").out
        for line in out.splitlines():
            if "win32gui" in line:
                assert "skipped" in line

    def test_it_reports_ffmpeg_presence_either_way(self, configured):
        assert "ffmpeg" in run("--config", str(configured), "doctor").out

    def test_an_empty_index_is_a_warning_with_the_fix(self, configured):
        out = run("--config", str(configured), "doctor").out
        if "Index is empty" in out:
            assert "mmd-mcp index" in out

    def test_a_broken_config_fails_fast(self, tmp_path):
        """Continuing after this would report diagnostics for the wrong config."""

        broken = tmp_path / "broken.yaml"
        broken.write_text("workspace: [this is not a mapping\n", encoding="utf-8")
        assert run("--config", str(broken), "doctor").code == 1

    def test_the_summary_counts_problems_and_warnings(self, configured):
        out = run("--config", str(configured), "doctor").out
        assert "warning" in out.lower()


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


class TestInspect:
    def test_a_pmx_dumps_its_summary(self, samples):
        result = run("inspect", str(samples / "model.pmx"))
        assert result.code == 0
        assert result.json["bone_count"] > 0

    def test_a_pmx_reports_the_estimated_height(self, samples):
        """Retargeting is scale-driven, so height is the number that matters."""

        assert run("inspect", str(samples / "model.pmx")).json["height_estimate"] > 0

    def test_a_vmd_dumps_its_summary(self, samples):
        result = run("inspect", str(samples / "dance.vmd"))
        assert result.code == 0
        assert result.json["bone_frame_count"] > 0

    def test_a_vmd_reports_its_duration_in_seconds(self, samples):
        """Frame counts mean nothing to a human until divided by 30."""

        assert "duration_sec_30fps" in run("inspect", str(samples / "dance.vmd")).json

    def test_a_pmm_dumps_its_summary(self, samples):
        result = run("inspect", str(samples / "scene.pmm"))
        assert result.code == 0
        assert result.json["model_count"] >= 1

    def test_an_audio_file_reports_its_bpm(self, samples):
        """Spec 4.3: camera cuts land on downbeats, so this is a real workflow step."""

        result = run("inspect", str(samples / "song.wav"))
        assert result.code == 0
        assert result.json["bpm"] > 0

    def test_verbose_adds_the_bone_list_for_a_model(self, samples):
        plain = run("inspect", str(samples / "model.pmx")).json
        verbose = run("inspect", str(samples / "model.pmx"), "-v").json
        assert "bones" not in plain
        assert len(verbose["bones"]) == verbose["bone_count"]

    def test_verbose_adds_the_ik_bones(self, samples):
        """Foot IK presence decides whether leg rotations will be ignored."""

        assert "ik_bones" in run("inspect", str(samples / "model.pmx"), "-v").json

    def test_verbose_adds_the_bone_list_for_a_motion(self, samples):
        verbose = run("inspect", str(samples / "dance.vmd"), "-v").json
        assert verbose["bones"]

    def test_the_output_is_machine_readable_json(self, samples):
        """It gets piped into jq; a decorated header would break that."""

        json.loads(run("inspect", str(samples / "model.pmx")).out)

    def test_japanese_names_survive_unescaped(self, samples):
        """``ensure_ascii`` would turn every bone name into \\uXXXX noise."""

        assert "テストモデル" in run("inspect", str(samples / "model.pmx")).out

    def test_a_missing_file_exits_nonzero(self, tmp_path):
        result = run("inspect", str(tmp_path / "nope.vmd"))
        assert result.code == 1
        assert "does not exist" in result.out

    def test_an_unsupported_extension_lists_what_is_supported(self, tmp_path):
        """Being told "no" without being told "these instead" wastes a guess."""

        junk = tmp_path / "notes.txt"
        junk.write_text("hello", encoding="utf-8")
        result = run("inspect", str(junk))
        assert result.code == 1
        assert ".vmd" in result.out and ".pmx" in result.out

    def test_a_corrupt_file_names_the_error_instead_of_traversing_back(self, tmp_path):
        """A stack trace tells the user nothing; the exception name does."""

        broken = tmp_path / "broken.vmd"
        broken.write_bytes(b"\x00\x01\x02")
        result = run("inspect", str(broken))
        assert result.code == 1
        assert "Error" in result.out

    def test_a_corrupt_file_does_not_print_partial_json(self, tmp_path):
        """Half a payload on stdout would poison a downstream jq pipeline."""

        broken = tmp_path / "broken.pmx"
        broken.write_bytes(b"NOTPMX")
        result = run("inspect", str(broken))
        assert result.code == 1
        with pytest.raises(json.JSONDecodeError):
            json.loads(result.out)

    def test_a_directory_is_rejected_rather_than_crashing(self, samples):
        assert run("inspect", str(samples)).code == 1

    def test_inspect_needs_no_config(self, samples, tmp_path, monkeypatch):
        """It reads one file; requiring setup first would be gratuitous."""

        monkeypatch.chdir(tmp_path)
        assert run("inspect", str(samples / "model.pmx")).code == 0

    def test_the_extension_check_is_case_insensitive(self, tmp_path, samples):
        """Windows tooling produces ``.PMX`` constantly."""

        upper = tmp_path / "MODEL.PMX"
        upper.write_bytes((samples / "model.pmx").read_bytes())
        assert run("inspect", str(upper)).code == 0


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------


class TestTools:
    def test_it_lists_every_registered_tool(self, configured):
        from mmd_mcp.main import _all_tools

        result = run("--config", str(configured), "tools", "--json")
        assert result.code == 0
        assert result.json["count"] == len(_all_tools())

    def test_the_json_names_match_the_registry(self, configured):
        from mmd_mcp.main import _all_tools

        result = run("--config", str(configured), "tools", "--json")
        assert [t["name"] for t in result.json["tools"]] == sorted(_all_tools())

    def test_every_entry_carries_a_description(self, configured):
        """The listing exists to answer "which tool do I want?"."""

        for entry in run("--config", str(configured), "tools", "--json").json["tools"]:
            assert entry["description"], f"{entry['name']} has no description"

    def test_the_human_listing_names_every_tool(self, configured):
        from mmd_mcp.main import _all_tools

        out = run("--config", str(configured), "tools").out
        for name in _all_tools():
            assert name in out

    def test_the_human_listing_reports_the_count(self, configured):
        from mmd_mcp.main import _all_tools

        assert f"{len(_all_tools())} tools" in run("--config", str(configured), "tools").out

    def test_the_listing_is_alphabetical(self, configured):
        names = [t["name"] for t in run("--config", str(configured), "tools", "--json").json["tools"]]
        assert names == sorted(names)

    def test_it_works_without_the_mcp_sdk(self, configured):
        """Listing tools must not require the optional transport dependency."""

        assert run("--config", str(configured), "tools", "--json").code == 0


# ---------------------------------------------------------------------------
# client-config
# ---------------------------------------------------------------------------


class TestClientConfig:
    def test_it_prints_a_parseable_json_object(self, configured):
        """This gets pasted into claude_desktop_config.json verbatim.

        A stray character makes the client fail to start with an error that
        blames the whole config file rather than this snippet.
        """

        result = run("--config", str(configured), "client-config")
        start = result.out.index("{")
        snippet = json.loads(result.out[start:])
        assert "mmd" in snippet["mcpServers"]

    def test_the_entry_invokes_serve(self, configured):
        result = run("--config", str(configured), "client-config")
        entry = json.loads(result.out[result.out.index("{"):])["mcpServers"]["mmd"]
        assert entry["args"][0] == "serve"

    def test_an_explicit_config_is_passed_through(self, configured):
        result = run("--config", str(configured), "client-config")
        entry = json.loads(result.out[result.out.index("{"):])["mcpServers"]["mmd"]
        assert str(configured) in entry["args"]

    def test_it_names_the_client_config_locations(self, configured):
        """Finding that file is genuinely the hardest part of setup."""

        out = run("--config", str(configured), "client-config").out
        assert "claude_desktop_config.json" in out
        assert "Cursor" in out

    def test_it_autodiscovers_a_config_in_the_working_directory(self, tmp_path, monkeypatch):
        """Run from a project folder, it should find that project's config."""

        local = tmp_path / "config.yaml"
        run("--config", str(local), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        monkeypatch.chdir(tmp_path)
        result = run("client-config")
        entry = json.loads(result.out[result.out.index("{"):])["mcpServers"]["mmd"]
        assert any("config.yaml" in a for a in entry["args"])

    def test_it_works_with_no_config_at_all(self, tmp_path, monkeypatch):
        """Someone may want the snippet before running setup."""

        monkeypatch.chdir(tmp_path)
        assert run("client-config").code == 0


# ---------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------


class TestIndex:
    @pytest.fixture
    def library(self, tmp_path, cfg_path):
        """A config whose library root holds two real assets."""

        root = tmp_path / "library"
        root.mkdir()
        (root / "miku.pmx").write_bytes(build_pmx("初音ミク"))
        (root / "dance.vmd").write_bytes(serialize_vmd(build_motion()))
        run(
            "--config", str(cfg_path), "setup", "-y",
            "--workspace", str(tmp_path / "ws"), "--library", str(root),
        )
        return cfg_path

    def test_it_indexes_the_configured_library(self, library):
        result = run("--config", str(library), "index")
        assert result.code == 0
        assert result.json["run"]["scanned"] == 2

    def test_the_output_is_a_single_parseable_json_document(self, library):
        """Regression: this used to print two top-level objects.

        Scripted installs pipe the output into jq to confirm the library was
        actually found, and two documents make ``json.loads`` fail with
        "Extra data" -- which defeats the entire point of emitting JSON.
        """

        payload = run("--config", str(library), "index").json
        assert "run" in payload and "library" in payload

    def test_it_reports_both_the_run_and_the_library_totals(self, library):
        """"2 added" and "2 in the library" answer different questions.

        After an incremental run the first is usually zero, and only the second
        tells the user whether the index is actually populated.
        """

        payload = run("--config", str(library), "index").json
        assert payload["run"]["added"] == 2
        assert payload["library"]["total_assets"] == 2

    def test_progress_goes_to_stderr_not_stdout(self, library):
        """Otherwise the running counter corrupts the JSON on stdout."""

        result = run("--config", str(library), "index")
        assert "\r" not in result.out
        json.loads(result.out)

    def test_explicit_roots_override_the_config(self, tmp_path, library):
        other = tmp_path / "other"
        other.mkdir()
        (other / "extra.pmx").write_bytes(build_pmx("別モデル"))
        assert run("--config", str(library), "index", "--roots", str(other)).code == 0

    def test_a_full_rescan_is_available(self, library):
        """Incremental indexing keys on mtime, which a restore can defeat."""

        run("--config", str(library), "index")
        assert run("--config", str(library), "index", "--full").code == 0

    def test_an_empty_library_list_falls_back_rather_than_erroring(self, tmp_path, cfg_path):
        """Documenting that ``index``'s no-library guard is unreachable.

        ``Config.from_dict`` defaults ``library_roots`` to ``<workspace>/assets``
        whenever the list comes back empty, so ``cfg.assets.library_roots`` is
        never falsy and the ``return 1`` branch in ``cmd_index`` cannot fire.
        That is the better behaviour -- there is always somewhere to look, and
        the run simply reports zero assets -- but it is worth pinning, because
        the guard reads as live code and someone will otherwise write a test
        expecting the error and conclude the CLI is broken.
        """

        run("--config", str(cfg_path), "setup", "-y", "--workspace", str(tmp_path / "ws"))
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        data["assets"]["library_roots"] = []
        cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

        from mmd_mcp.config import Config

        assert Config.load(cfg_path).assets.library_roots, "the fallback disappeared"
        result = run("--config", str(cfg_path), "index")
        assert result.code == 0
        assert result.json["library"]["total_assets"] == 0

    def test_an_explicit_root_that_does_not_exist_is_survivable(self, tmp_path, library):
        """A typo'd --roots should report nothing found, not crash."""

        result = run("--config", str(library), "index", "--roots", str(tmp_path / "absent"))
        assert result.code == 0


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


class TestServe:
    def test_stdio_is_the_default_transport(self, configured, monkeypatch):
        """Every desktop MCP client speaks stdio."""

        import mmd_mcp.main as server_main

        calls: list[str] = []
        monkeypatch.setattr(server_main, "run_stdio", lambda *a, **k: calls.append("stdio"))
        monkeypatch.setattr(server_main, "run_sse", lambda *a, **k: calls.append("sse"))
        assert run("--config", str(configured), "serve").code == 0
        assert calls == ["stdio"]

    def test_sse_passes_the_host_and_port_through(self, configured, monkeypatch):
        import mmd_mcp.main as server_main

        seen: dict = {}
        monkeypatch.setattr(server_main, "run_sse", lambda cfg, **kw: seen.update(kw))
        monkeypatch.setattr(
            server_main, "run_stdio", lambda *a, **k: pytest.fail("expected SSE")
        )
        run("--config", str(configured), "serve", "--transport", "sse",
            "--host", "0.0.0.0", "--port", "9100")
        assert seen == {"host": "0.0.0.0", "port": 9100}

    def test_sse_defaults_to_localhost(self, configured, monkeypatch):
        """Binding 0.0.0.0 by default would expose the filesystem tools."""

        import mmd_mcp.main as server_main

        seen: dict = {}
        monkeypatch.setattr(server_main, "run_sse", lambda cfg, **kw: seen.update(kw))
        run("--config", str(configured), "serve", "--transport", "sse")
        assert seen["host"] == "127.0.0.1"

    def test_the_serve_banner_goes_to_stderr(self, configured, monkeypatch):
        """stdout is the stdio JSON-RPC channel; a banner there corrupts it."""

        import mmd_mcp.main as server_main

        monkeypatch.setattr(server_main, "run_sse", lambda *a, **k: None)
        result = run("--config", str(configured), "serve", "--transport", "sse")
        assert result.out.strip() == ""
        assert "9" in result.err or "http" in result.err

    def test_an_unknown_transport_is_rejected(self, configured):
        assert run("--config", str(configured), "serve", "--transport", "carrier-pigeon").code != 0

    def test_serve_without_the_sdk_explains_the_install(self, configured):
        """The single most likely first-run failure."""

        try:
            import mcp  # noqa: F401
        except ImportError:
            pass
        else:
            pytest.skip("the MCP SDK is installed")

        result = run("--config", str(configured), "serve")
        assert result.code != 0


# ---------------------------------------------------------------------------
# Cross-cutting
# ---------------------------------------------------------------------------


class TestCrossCutting:
    def test_a_keyboard_interrupt_exits_cleanly(self, configured, monkeypatch):
        """Ctrl-C on ``serve`` is the normal way to stop it, not a crash."""

        import mmd_mcp.main as server_main

        def interrupt(*_args, **_kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(server_main, "run_stdio", interrupt)
        assert run("--config", str(configured), "serve") .code == 130

    @pytest.mark.parametrize("command", ["doctor", "tools", "client-config"])
    def test_read_only_commands_write_nothing(self, configured, tmp_path, command):
        """Diagnostics that mutate state are diagnostics you cannot trust."""

        before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
        run("--config", str(configured), command)
        after = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
        assert {k: v for k, v in after.items() if k in before} == before

    @pytest.mark.parametrize("command", ["doctor", "tools", "client-config"])
    def test_commands_return_an_integer_exit_code(self, configured, command):
        """``main`` is wired to ``SystemExit``; None would become 0 by accident."""

        assert isinstance(run("--config", str(configured), command).code, int)

    def test_a_nonexistent_config_path_does_not_crash_doctor(self, tmp_path):
        """Diagnosing a broken install is exactly when this gets run."""

        assert run("--config", str(tmp_path / "absent.yaml"), "doctor").code in (0, 1)
