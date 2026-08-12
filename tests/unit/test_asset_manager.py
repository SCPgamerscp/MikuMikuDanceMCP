"""Asset index and catalogue tests.

The behaviour this file protects hardest is the spec's **asset-instruction-first
rule**: when the user names a file, that file is used, full stop.  Search
ranking is only ever allowed to *suggest*.  An LLM that quietly swaps in a
similarly-named model is worse than one that asks, so several tests here assert
that ambiguity produces a question rather than a choice.

Everything runs against a throwaway library tree built on disk, so the walker,
the incremental mtime logic and the SQLite schema are all exercised for real.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from mmd_mcp.asset_manager import catalog, indexer
from mmd_mcp.parsers.vmd_parser import BoneFrame, MorphFrame, VmdMotion, serialize_vmd
from tests.mocks.fixtures import build_motion, build_pmm, build_pmx

# ---------------------------------------------------------------------------
# Library fixture
# ---------------------------------------------------------------------------


def _write_vmd(path: Path, motion: VmdMotion) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialize_vmd(motion))
    return path


@pytest.fixture
def library(workspace, tmp_path: Path) -> Path:
    """A small but realistically shaped MMD library.

    Deliberately includes the noise a real library has: a preview image, a
    readme, nested folders and file types we do not index.
    """
    from mmd_mcp.core.camera import Shot, shots_to_motion

    lib = tmp_path / "library"
    (lib / "models" / "Miku").mkdir(parents=True, exist_ok=True)
    (lib / "models" / "Rin").mkdir(parents=True, exist_ok=True)
    (lib / "motions").mkdir(parents=True, exist_ok=True)
    (lib / "effects").mkdir(parents=True, exist_ok=True)

    (lib / "models" / "Miku" / "Miku.pmx").write_bytes(build_pmx("初音ミク"))
    (lib / "models" / "Miku" / "sample.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (lib / "models" / "Miku" / "readme.txt").write_text("terms of use", encoding="utf-8")
    (lib / "models" / "Rin" / "Rin.pmx").write_bytes(build_pmx("鏡音リン"))

    _write_vmd(lib / "motions" / "dance.vmd", build_motion())
    _write_vmd(lib / "motions" / "camera_work.vmd", shots_to_motion([Shot(0, 30), Shot(60, 30)]))

    (lib / "effects" / "AutoLuminous.fx").write_text("// shader", encoding="utf-8")
    (lib / "stage.pmm").write_bytes(build_pmm(["Miku.pmx"]))
    return lib


@pytest.fixture
def indexed(library: Path) -> Path:
    indexer.build_index()
    return library


#: How many files the ``library`` fixture contains with an indexable extension.
LIBRARY_ASSET_COUNT = 6


# ===========================================================================
# Extension mapping
# ===========================================================================


class TestAssetExtensions:
    def test_the_formats_the_spec_names_are_all_recognised(self):
        for ext, kind in ((".vmd", "motion"), (".pmx", "model"),
                          (".pmm", "project"), (".fx", "effect")):
            assert indexer.ASSET_EXTENSIONS[ext] == kind

    def test_legacy_pmd_models_are_still_classified_as_models(self):
        # Plenty of beloved 2010-era models were never converted to PMX.
        assert indexer.ASSET_EXTENSIONS[".pmd"] == "model"

    def test_audio_is_indexed_because_lip_sync_and_bpm_need_it(self):
        assert indexer.ASSET_EXTENSIONS[".wav"] == "audio"
        assert indexer.ASSET_EXTENSIONS[".mp3"] == "audio"

    def test_every_extension_is_lowercase_and_dotted(self):
        for ext in indexer.ASSET_EXTENSIONS:
            assert ext.startswith(".") and ext == ext.lower()


# ===========================================================================
# Walking
# ===========================================================================


class TestIterAssetFiles:
    def test_known_asset_files_are_found_recursively(self, library):
        found = {p.name for p in indexer.iter_asset_files([library])}
        assert {"Miku.pmx", "Rin.pmx", "dance.vmd", "stage.pmm", "AutoLuminous.fx"} <= found

    def test_unrelated_files_are_not_indexed(self, library):
        found = {p.name for p in indexer.iter_asset_files([library])}
        assert "readme.txt" not in found
        assert "sample.png" not in found

    def test_the_extension_filter_narrows_the_walk(self, library):
        found = {p.suffix for p in indexer.iter_asset_files([library], extensions=[".pmx"])}
        assert found == {".pmx"}

    def test_the_filter_is_case_insensitive(self, library):
        (library / "models" / "SHOUT.PMX").write_bytes(build_pmx("大文字"))
        found = {p.name for p in indexer.iter_asset_files([library], extensions=[".pmx"])}
        assert "SHOUT.PMX" in found

    def test_hidden_and_dunder_folders_are_skipped(self, library):
        for folder in (".git", "__pycache__"):
            hidden = library / folder
            hidden.mkdir(exist_ok=True)
            (hidden / "junk.pmx").write_bytes(b"not a model")

        paths = [str(p) for p in indexer.iter_asset_files([library])]
        assert not any(".git" in p or "__pycache__" in p for p in paths)

    def test_a_missing_root_is_skipped_rather_than_raising(self, tmp_path):
        assert list(indexer.iter_asset_files([tmp_path / "does_not_exist"])) == []

    def test_multiple_roots_are_all_walked(self, library, tmp_path):
        other = tmp_path / "extra"
        other.mkdir()
        (other / "Len.pmx").write_bytes(build_pmx("鏡音レン"))
        found = {p.name for p in indexer.iter_asset_files([library, other])}
        assert "Miku.pmx" in found and "Len.pmx" in found

    def test_the_depth_limit_stops_runaway_recursion(self, tmp_path):
        """A pathologically nested library must not stall the scan."""
        current = tmp_path / "deep"
        for level in range(8):
            current = current / f"level{level}"
        current.mkdir(parents=True)
        (current / "buried.pmx").write_bytes(build_pmx("深い"))

        assert list(indexer.iter_asset_files([tmp_path / "deep"], max_depth=3)) == []
        assert len(list(indexer.iter_asset_files([tmp_path / "deep"], max_depth=12))) == 1


# ===========================================================================
# Metadata extraction
# ===========================================================================


class TestExtractMetadata:
    def test_a_pmx_yields_its_japanese_and_english_names(self, library):
        name, name_en, meta = indexer.extract_metadata(
            library / "models" / "Miku" / "Miku.pmx", "model"
        )
        assert name == "初音ミク"
        assert name_en
        assert meta["pmx_version"] == pytest.approx(2.0)

    def test_a_vmd_yields_timing_and_the_bones_it_animates(self, library):
        name, _, meta = indexer.extract_metadata(library / "motions" / "dance.vmd", "motion")
        assert name == "テストモデル"
        assert meta["max_frame"] > 0
        assert meta["duration_sec"] > 0
        assert "センター" in meta["bones"]

    def test_the_cached_bone_list_is_capped_so_the_db_stays_small(self, tmp_path):
        motion = VmdMotion(model_name="big")
        for i in range(120):
            motion.add_bone_frame(BoneFrame(name=f"ボーン{i}", frame=0))
        path = _write_vmd(tmp_path / "big.vmd", motion)

        _, _, meta = indexer.extract_metadata(path, "motion")
        assert meta["bone_count"] == 120
        assert len(meta["bones"]) == 40

    def test_a_camera_vmd_is_flagged_as_such(self, library):
        _, _, meta = indexer.extract_metadata(library / "motions" / "camera_work.vmd", "motion")
        assert meta["has_camera"] is True

    def test_a_pmm_yields_its_model_list_and_output_resolution(self, library):
        _, _, meta = indexer.extract_metadata(library / "stage.pmm", "project")
        assert meta["model_count"] == 1
        assert meta["output_resolution"] == [1920, 1080]

    def test_a_corrupt_file_records_the_error_instead_of_aborting_the_scan(self, tmp_path):
        """One broken download must not stop a 50 000-file library indexing."""
        broken = tmp_path / "broken.pmx"
        broken.write_bytes(b"this is not a PMX at all")

        name, name_en, meta = indexer.extract_metadata(broken, "model")
        assert name == "" and name_en == ""
        assert "parse_error" in meta

    def test_an_unknown_kind_yields_empty_metadata_without_complaint(self, library):
        assert indexer.extract_metadata(library / "effects" / "AutoLuminous.fx", "effect") == (
            "", "", {}
        )


# ===========================================================================
# build_index
# ===========================================================================


class TestBuildIndex:
    def test_a_first_scan_adds_every_asset(self, library):
        stats = indexer.build_index()
        assert stats.added == LIBRARY_ASSET_COUNT
        assert stats.updated == 0
        assert stats.skipped == 0
        assert stats.errors == []

    def test_the_records_carry_kind_folder_and_display_name(self, indexed):
        record = next(r for r in indexer.search() if r.name == "Miku")
        assert record.kind == "model"
        assert record.extension == ".pmx"
        assert record.display_name == "初音ミク"
        assert record.folder.endswith("Miku")
        assert record.size_bytes > 0

    def test_a_second_scan_changes_nothing_and_says_so(self, indexed):
        """Incremental scanning is what makes rescans usable on a big library."""
        stats = indexer.build_index()
        assert stats.added == 0
        assert stats.updated == 0
        assert stats.skipped == LIBRARY_ASSET_COUNT

    def test_a_modified_file_is_re_indexed(self, indexed):
        target = indexed / "models" / "Rin" / "Rin.pmx"
        target.write_bytes(build_pmx("鏡音リン改"))
        future = time.time() + 10
        os.utime(target, (future, future))

        stats = indexer.build_index()
        assert stats.updated == 1
        assert stats.added == 0
        assert indexer.get_by_path(str(target)).display_name == "鏡音リン改"

    def test_a_deleted_file_is_pruned_from_the_index(self, indexed):
        removed = indexed / "motions" / "dance.vmd"
        removed.unlink()

        stats = indexer.build_index()
        assert stats.removed == 1
        assert indexer.get_by_path(str(removed)) is None

    def test_a_full_rescan_rebuilds_everything(self, indexed):
        stats = indexer.build_index(full_rescan=True)
        assert stats.added == LIBRARY_ASSET_COUNT
        assert stats.skipped == 0

    def test_metadata_extraction_can_be_skipped_for_a_fast_first_pass(self, library):
        indexer.build_index(extract_meta=False)
        record = next(r for r in indexer.search() if r.name == "Miku")
        assert record.display_name == ""
        assert record.metadata == {}

    def test_explicit_roots_override_the_configured_library(self, library, tmp_path):
        other = tmp_path / "other"
        other.mkdir()
        (other / "Neru.pmx").write_bytes(build_pmx("亞北ネル"))

        indexer.build_index(roots=[other])
        assert {r.name for r in indexer.search()} == {"Neru"}

    def test_the_progress_callback_reports_scanned_count_and_path(self, tmp_path, workspace):
        """Spec 5 requires live progress; the arity of this callback matters."""
        big = tmp_path / "big_library"
        big.mkdir()
        for i in range(205):
            (big / f"model{i:03d}.pmx").write_bytes(build_pmx(f"model{i}"))

        seen: list[tuple[int, str]] = []
        indexer.build_index(roots=[big], extract_meta=False,
                            progress_callback=lambda n, key: seen.append((n, key)))

        assert [n for n, _ in seen] == [100, 200]
        assert all(k.endswith(".pmx") for _, k in seen)

    def test_an_unreadable_file_is_recorded_as_an_error_and_scanning_continues(
        self, library, monkeypatch
    ):
        real_stat = Path.stat

        def flaky_stat(self, **kwargs):
            if self.name == "Rin.pmx":
                raise OSError("Permission denied")
            return real_stat(self, **kwargs)

        monkeypatch.setattr(Path, "stat", flaky_stat)
        stats = indexer.build_index()
        monkeypatch.undo()

        assert len(stats.errors) == 1
        assert "Rin.pmx" in stats.errors[0]
        # The other assets still landed -- one bad file is not fatal.
        assert stats.added == LIBRARY_ASSET_COUNT - 1

    def test_an_empty_library_is_not_an_error(self, workspace, tmp_path):
        stats = indexer.build_index(roots=[tmp_path / "nothing_here"])
        assert stats.scanned == 0
        assert stats.added == 0

    def test_the_stats_summary_is_json_safe(self, library):
        payload = indexer.build_index().to_dict()
        json.dumps(payload)
        assert payload["error_count"] == 0
        assert payload["elapsed_sec"] >= 0

    def test_the_error_list_in_the_summary_is_truncated(self):
        payload = indexer.IndexStats(errors=[f"e{i}" for i in range(50)]).to_dict()
        assert payload["error_count"] == 50
        assert len(payload["errors"]) == 20


# ===========================================================================
# Search
# ===========================================================================


class TestSearch:
    def test_an_empty_query_lists_the_whole_library(self, indexed):
        assert len(indexer.search()) == LIBRARY_ASSET_COUNT

    def test_a_name_substring_finds_the_asset(self, indexed):
        assert [r.name for r in indexer.search("Miku")] == ["Miku"]

    def test_search_is_case_insensitive_on_ascii_names(self, indexed):
        assert [r.name for r in indexer.search("miku")] == ["Miku"]

    def test_a_japanese_display_name_is_searchable(self, indexed):
        """CJK is the normal case for MMD assets, not an edge case."""
        assert [r.name for r in indexer.search("初音")] == ["Miku"]

    def test_a_kind_filter_restricts_the_result_set(self, indexed):
        assert {r.kind for r in indexer.search(kind="model")} == {"model"}
        assert len(indexer.search(kind="motion")) == 2

    def test_a_query_and_kind_filter_combine(self, indexed):
        assert indexer.search("Miku", kind="motion") == []
        assert len(indexer.search("Miku", kind="model")) == 1

    def test_the_limit_is_respected(self, indexed):
        assert len(indexer.search(limit=2)) == 2

    def test_an_exact_name_match_outranks_a_partial_one(self, library):
        (library / "models" / "Miku_v2_extended_edition.pmx").write_bytes(build_pmx("ミクv2"))
        indexer.build_index()

        results = indexer.search("Miku", kind="model")
        assert results[0].name == "Miku"
        assert results[0].score > results[1].score

    def test_scores_are_bounded_and_descending(self, indexed):
        scores = [r.score for r in indexer.search("Miku")]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 <= s <= 1.0 for s in scores)

    def test_a_no_query_listing_is_newest_first(self, indexed):
        mtimes = [r.mtime for r in indexer.search()]
        assert mtimes == sorted(mtimes, reverse=True)

    def test_a_query_matching_nothing_returns_an_empty_list(self, indexed):
        assert indexer.search("絶対に存在しないモデル") == []

    def test_a_quote_in_the_query_cannot_break_the_sql(self, indexed):
        assert indexer.search("'; DROP TABLE assets; --") == []
        assert len(indexer.search()) == LIBRARY_ASSET_COUNT

    def test_get_by_path_returns_the_exact_record(self, indexed):
        path = str(indexed / "models" / "Miku" / "Miku.pmx")
        record = indexer.get_by_path(path)
        assert record is not None
        assert record.path == path

    def test_get_by_path_returns_none_for_an_unindexed_file(self, indexed):
        assert indexer.get_by_path("/nowhere/at/all.pmx") is None

    def test_a_record_serialises_to_a_json_safe_dict(self, indexed):
        payload = indexer.search("Miku")[0].to_dict()
        json.dumps(payload, ensure_ascii=False)
        assert set(payload) >= {"path", "name", "kind", "size_mb", "match_score"}

    def test_corrupt_metadata_json_degrades_to_an_empty_dict(self, indexed):
        path = str(indexed / "models" / "Miku" / "Miku.pmx")
        with indexer.open_db() as conn:
            conn.execute("UPDATE assets SET metadata_json = ? WHERE path = ?", ("{oops", path))

        assert indexer.get_by_path(path).metadata == {}


# ===========================================================================
# Library statistics
# ===========================================================================


class TestStats:
    def test_the_totals_and_kind_breakdown_are_reported(self, indexed):
        payload = indexer.stats()
        assert payload["total_assets"] == LIBRARY_ASSET_COUNT
        assert payload["by_kind"]["model"] == 2
        assert payload["by_kind"]["motion"] == 2
        assert payload["by_kind"]["project"] == 1

    def test_the_keys_are_exactly_what_the_tool_layer_reads(self, indexed):
        # asset_tools.py destructures these by name; a rename here is a silent
        # KeyError there.
        assert set(indexer.stats()) == {
            "total_assets", "total_size_gb", "by_kind", "last_indexed"
        }

    def test_the_total_size_is_reported_in_gigabytes(self, indexed):
        assert indexer.stats()["total_size_gb"] >= 0.0

    def test_the_last_indexed_timestamp_is_human_readable(self, indexed):
        time.strptime(indexer.stats()["last_indexed"], "%Y-%m-%d %H:%M:%S")

    def test_an_empty_index_reports_zeros_and_no_timestamp(self, workspace):
        payload = indexer.stats()
        assert payload["total_assets"] == 0
        assert payload["by_kind"] == {}
        assert payload["last_indexed"] is None

    def test_clear_index_empties_the_table_and_reports_the_count(self, indexed):
        assert indexer.clear_index() == LIBRARY_ASSET_COUNT
        assert indexer.search() == []
        assert indexer.clear_index() == 0

    def test_the_database_is_created_on_demand_under_the_workspace(self, workspace):
        with indexer.open_db() as conn:
            conn.execute("SELECT 1")
        assert (workspace.workspace.root / ".cache" / "assets.sqlite3").exists()


# ===========================================================================
# resolve_asset -- the asset-instruction-first rule
# ===========================================================================


class TestResolveAsset:
    def test_an_explicit_path_is_used_verbatim_without_consulting_the_index(self, library):
        """The user named a file. That file is the answer. No search, no override."""
        target = library / "models" / "Rin" / "Rin.pmx"
        result = catalog.resolve_asset(str(target))

        assert result.source == "explicit_path"
        assert result.resolved == str(target)
        assert result.needs_user_choice is False

    def test_an_explicit_path_wins_even_when_the_index_is_completely_empty(self, library):
        target = library / "models" / "Miku" / "Miku.pmx"
        assert indexer.search() == [], "library must be unindexed for this test"
        assert catalog.resolve_asset(str(target)).resolved == str(target)

    def test_surrounding_quotes_from_a_copy_paste_are_stripped(self, library):
        target = library / "models" / "Miku" / "Miku.pmx"
        for quoted in (f'"{target}"', f"'{target}'"):
            assert catalog.resolve_asset(quoted).resolved == str(target)

    def test_surrounding_whitespace_is_stripped(self, library):
        target = library / "models" / "Miku" / "Miku.pmx"
        assert catalog.resolve_asset(f"  {target}  ").resolved == str(target)

    def test_a_directory_is_not_accepted_as_an_asset(self, library):
        assert catalog.resolve_asset(str(library / "models")).source != "explicit_path"

    def test_a_path_outside_the_readable_roots_is_refused_with_a_reason(
        self, workspace, tmp_path
    ):
        outside = tmp_path.parent / "outside_asset.pmx"
        outside.write_bytes(build_pmx("圏外"))

        result = catalog.resolve_asset(str(outside))
        assert result.resolved is None
        assert result.message

    def test_a_unique_index_match_resolves_without_asking(self, indexed):
        result = catalog.resolve_asset("Miku", kind="model")
        assert result.source == "unique_match"
        assert result.resolved.endswith("Miku.pmx")
        assert result.needs_user_choice is False

    def test_an_ambiguous_name_returns_candidates_and_asks_the_user(self, library):
        """Guessing here is how an LLM silently ruins someone's project.

        Note there is deliberately no file named exactly "Luka": an exact hit
        is *not* ambiguous, and is covered separately below.
        """
        models = library / "models"
        for name in ("LukaAppend", "LukaSakura", "LukaMetal"):
            (models / f"{name}.pmx").write_bytes(build_pmx(name))
        indexer.build_index()

        result = catalog.resolve_asset("Luka", kind="model")
        assert result.source == "ambiguous"
        assert result.resolved is None
        assert result.needs_user_choice is True
        assert len(result.candidates) >= 3

    def test_the_ambiguity_message_tells_the_llm_not_to_guess(self, library):
        models = library / "models"
        for name in ("LukaA", "LukaB", "LukaC"):
            (models / f"{name}.pmx").write_bytes(build_pmx(name))
        indexer.build_index()

        assert "do not guess" in catalog.resolve_asset("Luka", kind="model").message.lower()

    def test_an_exact_name_hit_beats_several_partial_ones(self, library):
        models = library / "models"
        (models / "Miku_summer.pmx").write_bytes(build_pmx("ミク夏"))
        (models / "Miku_winter.pmx").write_bytes(build_pmx("ミク冬"))
        indexer.build_index()

        result = catalog.resolve_asset("Miku", kind="model")
        assert result.source == "unique_match"
        assert Path(result.resolved).stem == "Miku"

    def test_nothing_found_explains_the_two_ways_forward(self, indexed):
        result = catalog.resolve_asset("存在しないモデル")
        assert result.source == "not_found"
        assert result.resolved is None
        assert "path" in result.message
        assert "index_assets" in result.message

    def test_an_empty_reference_is_rejected_immediately(self, workspace):
        result = catalog.resolve_asset("   ")
        assert result.source == "not_found"
        assert "Empty" in result.message

    def test_the_kind_filter_prevents_resolving_a_motion_as_a_model(self, indexed):
        assert catalog.resolve_asset("dance", kind="model").source == "not_found"
        assert catalog.resolve_asset("dance", kind="motion").source == "unique_match"

    def test_max_candidates_bounds_how_many_choices_the_user_is_shown(self, library):
        models = library / "models"
        for i in range(12):
            (models / f"Luka{i:02d}.pmx").write_bytes(build_pmx(f"ルカ{i}"))
        indexer.build_index()

        result = catalog.resolve_asset("Luka", kind="model", max_candidates=4)
        assert len(result.candidates) <= 4

    def test_the_payload_is_json_safe_and_caps_the_candidate_list(self, library):
        models = library / "models"
        for i in range(20):
            (models / f"Luka{i:02d}.pmx").write_bytes(build_pmx(f"ルカ{i}"))
        indexer.build_index()

        payload = catalog.resolve_asset("Luka", kind="model", max_candidates=20).to_dict()
        json.dumps(payload, ensure_ascii=False)
        assert len(payload["candidates"]) <= 10
        assert payload["needs_user_choice"] is True


# ===========================================================================
# Browsing
# ===========================================================================


class TestBrowse:
    def test_browsing_returns_results_alongside_the_library_summary(self, indexed):
        payload = catalog.browse()
        assert payload["result_count"] == LIBRARY_ASSET_COUNT
        assert payload["library"]["total_assets"] == LIBRARY_ASSET_COUNT

    def test_the_filter_used_is_echoed_back(self, indexed):
        assert catalog.browse(kind="model", query="Miku")["filter"] == {
            "kind": "model", "query": "Miku"
        }

    def test_the_note_restates_the_user_instruction_first_rule(self, indexed):
        note = catalog.browse()["note"]
        assert "explicit choice" in note
        assert "never substitute" in note

    def test_a_kind_filter_narrows_the_listing(self, indexed):
        assert {r["kind"] for r in catalog.browse(kind="motion")["results"]} == {"motion"}

    def test_the_limit_is_respected(self, indexed):
        assert len(catalog.browse(limit=2)["results"]) == 2

    def test_the_whole_payload_is_json_safe(self, indexed):
        json.dumps(catalog.browse(), ensure_ascii=False)

    def test_the_convenience_listers_filter_by_their_kind(self, indexed):
        assert {r["kind"] for r in catalog.list_models()} == {"model"}
        assert {r["kind"] for r in catalog.list_motions()} == {"motion"}
        assert {r["kind"] for r in catalog.list_effects()} == {"effect"}

    def test_browsing_an_empty_library_is_not_an_error(self, workspace):
        payload = catalog.browse()
        assert payload["result_count"] == 0
        assert payload["results"] == []


# ===========================================================================
# Compatibility
# ===========================================================================


class TestCheckCompatibility:
    def test_a_motion_built_for_the_model_is_reported_as_excellent(self, indexed):
        report = catalog.check_compatibility(
            str(indexed / "models" / "Miku" / "Miku.pmx"),
            str(indexed / "motions" / "dance.vmd"),
        )
        assert report.verdict == "excellent"
        assert report.bone_coverage == pytest.approx(1.0)
        assert report.needs_retarget is False

    def test_a_fully_compatible_pair_says_load_and_play(self, indexed):
        report = catalog.check_compatibility(
            str(indexed / "models" / "Miku" / "Miku.pmx"),
            str(indexed / "motions" / "dance.vmd"),
        )
        assert any("Fully compatible" in n for n in report.notes)

    def test_foreign_bones_are_listed_as_missing_with_a_retarget_hint(self, indexed):
        motion = VmdMotion(model_name="mixamo")
        for bone in ("mixamo_thing_a", "mixamo_thing_b", "mixamo_thing_c"):
            motion.add_bone_frame(BoneFrame(name=bone, frame=0))
        path = _write_vmd(indexed / "motions" / "foreign.vmd", motion)

        report = catalog.check_compatibility(
            str(indexed / "models" / "Miku" / "Miku.pmx"), str(path)
        )
        assert report.missing_bones
        assert report.needs_retarget is True
        assert any("retarget_motion" in n for n in report.notes)

    def test_an_entirely_foreign_rig_is_called_incompatible(self, indexed):
        motion = VmdMotion(model_name="alien")
        for i in range(20):
            motion.add_bone_frame(BoneFrame(name=f"tentacle_{i}", frame=0))
        path = _write_vmd(indexed / "motions" / "alien.vmd", motion)

        report = catalog.check_compatibility(
            str(indexed / "models" / "Miku" / "Miku.pmx"), str(path)
        )
        assert report.verdict == "incompatible"

    def test_missing_morphs_are_reported_separately_from_bones(self, indexed):
        # Kept short on purpose: VMD morph names are a 15-byte fixed Shift-JIS
        # field, so a longer Japanese name is legitimately truncated on write.
        motion = VmdMotion(model_name="test")
        motion.add_bone_frame(BoneFrame(name="センター", frame=0))
        motion.add_morph_frame(MorphFrame(name="架空モーフ", frame=0, weight=1.0))
        path = _write_vmd(indexed / "motions" / "morphs.vmd", motion)

        report = catalog.check_compatibility(
            str(indexed / "models" / "Miku" / "Miku.pmx"), str(path)
        )
        assert report.missing_morphs == ["架空モーフ"]
        assert report.matched_bones == ["センター"]
        assert any("facial animation" in n for n in report.notes)

    def test_a_camera_vmd_is_flagged_so_it_is_not_loaded_onto_a_model(self, indexed):
        """Loading a camera VMD as a model motion is a classic beginner mistake."""
        report = catalog.check_compatibility(
            str(indexed / "models" / "Miku" / "Miku.pmx"),
            str(indexed / "motions" / "camera_work.vmd"),
        )
        assert any("camera" in n.lower() for n in report.notes)

    def test_coverage_degrades_gracefully_on_an_empty_vmd(self, indexed):
        path = _write_vmd(indexed / "motions" / "empty.vmd", VmdMotion(model_name="empty"))
        report = catalog.check_compatibility(
            str(indexed / "models" / "Miku" / "Miku.pmx"), str(path)
        )
        assert report.bone_coverage == 0.0
        # Nothing missing means nothing lost, so morph coverage is complete.
        assert report.morph_coverage == 1.0

    def test_a_verdict_is_produced_for_every_coverage_band(self):
        def verdict(matched: int, missing: int) -> str:
            return catalog.CompatibilityReport(
                model_path="m", motion_path="v",
                matched_bones=[f"a{i}" for i in range(matched)],
                missing_bones=[f"b{i}" for i in range(missing)],
            ).verdict

        assert verdict(100, 0) == "excellent"
        assert verdict(90, 10) == "good"
        assert verdict(60, 40) == "needs_retarget"
        assert verdict(10, 90) == "incompatible"

    def test_the_report_payload_is_json_safe_and_truncated(self, indexed):
        motion = VmdMotion(model_name="many")
        for i in range(80):
            motion.add_bone_frame(BoneFrame(name=f"unknown_{i}", frame=0))
        path = _write_vmd(indexed / "motions" / "many.vmd", motion)

        payload = catalog.check_compatibility(
            str(indexed / "models" / "Miku" / "Miku.pmx"), str(path)
        ).to_dict()
        json.dumps(payload, ensure_ascii=False)
        assert len(payload["missing_bones"]) == 30
        assert payload["verdict"] == "incompatible"

    def test_an_unreadable_model_path_is_refused_by_the_sandbox(self, indexed, tmp_path):
        outside = tmp_path.parent / "outside_model.pmx"
        outside.write_bytes(build_pmx("圏外"))
        with pytest.raises(PermissionError):
            catalog.check_compatibility(str(outside), str(indexed / "motions" / "dance.vmd"))


class TestFindCompatibleMotions:
    def test_a_matching_motion_is_found_from_the_cached_bone_lists(self, indexed):
        results = catalog.find_compatible_motions(
            str(indexed / "models" / "Miku" / "Miku.pmx")
        )
        assert any(r["name"] == "dance" for r in results)

    def test_coverage_is_reported_per_candidate(self, indexed):
        results = catalog.find_compatible_motions(
            str(indexed / "models" / "Miku" / "Miku.pmx")
        )
        assert results
        assert all(0.0 <= r["bone_coverage"] <= 1.0 for r in results)

    def test_results_are_ordered_best_fit_first(self, indexed):
        partial = VmdMotion(model_name="partial")
        partial.add_bone_frame(BoneFrame(name="センター", frame=0))
        for i in range(3):
            partial.add_bone_frame(BoneFrame(name=f"foreign{i}", frame=0))
        _write_vmd(indexed / "motions" / "partial.vmd", partial)
        indexer.build_index()

        coverages = [
            r["bone_coverage"]
            for r in catalog.find_compatible_motions(
                str(indexed / "models" / "Miku" / "Miku.pmx"), min_coverage=0.0
            )
        ]
        assert coverages == sorted(coverages, reverse=True)

    def test_a_high_coverage_threshold_excludes_poor_fits(self, indexed):
        poor = VmdMotion(model_name="poor")
        for i in range(10):
            poor.add_bone_frame(BoneFrame(name=f"foreign{i}", frame=0))
        _write_vmd(indexed / "motions" / "poor.vmd", poor)
        indexer.build_index()

        strict = catalog.find_compatible_motions(
            str(indexed / "models" / "Miku" / "Miku.pmx"), min_coverage=0.95
        )
        assert not any(r["name"] == "poor" for r in strict)

    def test_the_limit_bounds_the_result_set(self, indexed):
        assert len(
            catalog.find_compatible_motions(
                str(indexed / "models" / "Miku" / "Miku.pmx"), limit=1, min_coverage=0.0
            )
        ) <= 1

    def test_motions_without_a_cached_bone_list_are_skipped_not_guessed(self, library):
        indexer.build_index(extract_meta=False)
        assert catalog.find_compatible_motions(
            str(library / "models" / "Miku" / "Miku.pmx"), min_coverage=0.0
        ) == []

    def test_an_empty_index_yields_no_suggestions(self, library):
        assert catalog.find_compatible_motions(
            str(library / "models" / "Miku" / "Miku.pmx")
        ) == []

    def test_the_result_is_json_safe(self, indexed):
        json.dumps(
            catalog.find_compatible_motions(str(indexed / "models" / "Miku" / "Miku.pmx")),
            ensure_ascii=False,
        )


# ===========================================================================
# Thumbnails
# ===========================================================================


class TestThumbnails:
    def test_the_cache_filename_is_stable_across_processes(self, workspace):
        """A per-process salt here means the thumbnail cache never once hits.

        Python's builtin ``hash()`` is randomised by PYTHONHASHSEED, so this
        must use a real digest -- otherwise every server restart orphans the
        whole thumbnail cache.
        """
        import subprocess
        import sys

        script = (
            "from mmd_mcp.asset_manager.catalog import thumbnail_path_for;"
            "print(thumbnail_path_for('C:/MMD/Miku/Miku.pmx').name)"
        )
        repo = Path(__file__).resolve().parents[2]
        names = {
            subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True, text=True, cwd=str(repo),
            ).stdout.strip()
            for _ in range(3)
        }
        assert len(names) == 1, f"unstable thumbnail names: {names}"
        assert names != {""}

    def test_the_filename_keeps_the_asset_stem_so_it_is_human_readable(self, workspace):
        assert catalog.thumbnail_path_for("C:/MMD/Miku/Miku.pmx").name.startswith("Miku_")

    def test_different_assets_with_the_same_stem_get_different_files(self, workspace):
        assert catalog.thumbnail_path_for("C:/MMD/A/Miku.pmx") != catalog.thumbnail_path_for(
            "C:/MMD/B/Miku.pmx"
        )

    def test_thumbnails_live_under_the_workspace_cache_by_default(self, workspace):
        assert workspace.workspace.root in catalog.thumbnail_path_for("Miku.pmx").parents

    def test_an_artist_supplied_preview_is_preferred_over_rendering_one(self, library):
        """A distributed model's own sample image beats anything we can render."""
        found = catalog.find_existing_thumbnail(
            str(library / "models" / "Miku" / "Miku.pmx")
        )
        assert found is not None
        assert Path(found).name == "sample.png"

    def test_an_image_named_after_the_model_wins_over_a_generic_one(self, library):
        folder = library / "models" / "Miku"
        (folder / "Miku.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        assert Path(catalog.find_existing_thumbnail(str(folder / "Miku.pmx"))).name == "Miku.png"

    def test_a_folder_with_no_images_yields_nothing(self, library):
        assert catalog.find_existing_thumbnail(
            str(library / "models" / "Rin" / "Rin.pmx")
        ) is None

    def test_a_missing_folder_yields_nothing_rather_than_raising(self, workspace):
        assert catalog.find_existing_thumbnail("/nowhere/at/all/Miku.pmx") is None

    def test_any_image_in_the_folder_is_used_as_a_last_resort(self, library):
        folder = library / "models" / "Rin"
        (folder / "random_screenshot.jpg").write_bytes(b"\xff\xd8\xff")
        assert Path(
            catalog.find_existing_thumbnail(str(folder / "Rin.pmx"))
        ).name == "random_screenshot.jpg"

    def test_attaching_thumbnails_fills_the_field_and_persists_it(self, indexed):
        records = indexer.search(kind="model")
        catalog.attach_thumbnails(records)

        miku = next(r for r in records if r.name == "Miku")
        assert miku.thumbnail is not None
        assert indexer.get_by_path(miku.path).thumbnail == miku.thumbnail

    def test_an_already_known_thumbnail_is_not_re_searched(self, indexed):
        records = indexer.search(kind="model")
        for record in records:
            record.thumbnail = "explicit.png"
        catalog.attach_thumbnails(records)
        assert {r.thumbnail for r in records} == {"explicit.png"}

    def test_a_record_with_no_available_image_is_left_alone(self, indexed):
        records = [r for r in indexer.search(kind="model") if r.name == "Rin"]
        catalog.attach_thumbnails(records)
        assert records[0].thumbnail is None

    def test_attaching_returns_the_same_records_for_chaining(self, indexed):
        records = indexer.search(kind="model")
        assert [r.path for r in catalog.attach_thumbnails(records)] == [
            r.path for r in records
        ]

    def test_registering_a_thumbnail_for_an_unknown_path_is_a_no_op(self, indexed):
        catalog.register_thumbnail("/nowhere.pmx", "x.png")
        assert indexer.get_by_path("/nowhere.pmx") is None
