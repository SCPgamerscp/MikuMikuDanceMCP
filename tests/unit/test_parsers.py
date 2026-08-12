"""Binary format tests: .vmd, .pmx, .pmm.

The parsers are the foundation -- every other layer trusts their output -- so
these tests check byte-level round-trips rather than just "did it not crash".
"""

from __future__ import annotations

import struct

import pytest

from mmd_mcp.parsers import pmm_parser, pmx_parser, vmd_parser
from mmd_mcp.parsers.binary_io import decode_fixed, encode_fixed
from mmd_mcp.parsers.vmd_parser import BoneFrame, CameraFrame, LightFrame, MorphFrame, VmdMotion
from tests.mocks.fixtures import STANDARD_SKELETON, build_pmm, build_pmx

# ---------------------------------------------------------------------------
# Shift-JIS fixed strings
# ---------------------------------------------------------------------------


def test_fixed_string_roundtrip_japanese():
    raw = encode_fixed("センター", 15)
    assert len(raw) == 15
    assert decode_fixed(raw) == "センター"


def test_fixed_string_never_splits_a_multibyte_char():
    # 8 kanji = 16 Shift-JIS bytes forced into a 15-byte field.
    raw = encode_fixed("右手首補助ボーン名前", 15)
    assert len(raw) == 15
    # The truncated result must still decode cleanly -- no half characters.
    text = decode_fixed(raw)
    assert text and "\ufffd" not in text


# ---------------------------------------------------------------------------
# VMD
# ---------------------------------------------------------------------------


def test_vmd_roundtrip_preserves_everything():
    motion = VmdMotion(model_name="初音ミク")
    motion.bone_frames = [
        BoneFrame(name="センター", frame=0, position=(1.0, 2.0, 3.0)),
        BoneFrame(name="頭", frame=42, rotation=(0.1, 0.2, 0.3, 0.9273618)),
    ]
    motion.morph_frames = [MorphFrame(name="あ", frame=7, weight=0.75)]
    motion.camera_frames = [CameraFrame(frame=0, distance=-30.0, fov=45)]
    motion.light_frames = [LightFrame(frame=0, color=(0.9, 0.8, 0.7))]

    reloaded = vmd_parser.parse_vmd(vmd_parser.serialize_vmd(motion))

    assert reloaded.model_name == "初音ミク"
    assert reloaded.signature.startswith("Vocaloid Motion Data")
    assert len(reloaded.bone_frames) == 2
    assert reloaded.bone_frames[0].name == "センター"
    assert reloaded.bone_frames[0].position == pytest.approx((1.0, 2.0, 3.0), abs=1e-5)
    assert reloaded.bone_frames[1].frame == 42
    assert reloaded.bone_frames[1].rotation == pytest.approx((0.1, 0.2, 0.3, 0.9273618), abs=1e-6)
    assert reloaded.morph_frames[0].weight == pytest.approx(0.75, abs=1e-6)
    assert reloaded.camera_frames[0].fov == 45
    assert reloaded.light_frames[0].color == pytest.approx((0.9, 0.8, 0.7), abs=1e-6)


def test_vmd_header_is_exactly_30_and_20_bytes():
    data = vmd_parser.serialize_vmd(VmdMotion(model_name="ミク"))
    assert data[:24] == b"Vocaloid Motion Data 0002"[:24]
    # The bone-count u32 sits immediately after the 30 + 20 byte header.
    assert struct.unpack_from("<I", data, 50)[0] == 0


def test_bezier_interpolation_survives_a_roundtrip():
    """MMD mirrors interpolation data across four 16-byte blocks."""
    frame = BoneFrame(name="センター", frame=0)
    frame.set_bezier(0, 20, 20, 107, 107)   # X
    frame.set_bezier(3, 64, 0, 64, 127)     # rotation
    motion = VmdMotion(bone_frames=[frame])

    reloaded = vmd_parser.parse_vmd(vmd_parser.serialize_vmd(motion))
    back = reloaded.bone_frames[0]
    assert back.get_bezier(0) == (20, 20, 107, 107)
    assert back.get_bezier(3) == (64, 0, 64, 127)


def test_vmd_rejects_a_bad_signature():
    with pytest.raises(ValueError, match="[Nn]ot a"):
        vmd_parser.parse_vmd(b"NOT A VMD FILE" + b"\x00" * 200)


def test_vmd_truncated_file_reports_position():
    good = vmd_parser.serialize_vmd(
        VmdMotion(bone_frames=[BoneFrame(name="頭", frame=0)])
    )
    with pytest.raises(EOFError):
        vmd_parser.parse_vmd(good[:60])


def test_motion_helpers(motion):
    assert motion.max_frame == 30
    assert set(motion.bone_names) == {"センター", "頭", "左腕"}
    assert set(motion.morph_names) == {"あ", "まばたき"}
    assert len(motion.frames_for_bone("センター")) == 2

    motion.shift(10)
    assert min(f.frame for f in motion.bone_frames) == 10
    assert motion.max_frame == 40


def test_motion_shift_never_produces_negative_frames(motion):
    """Frame numbers are unsigned in the file format."""
    motion.shift(-1000)
    assert all(f.frame >= 0 for f in motion.bone_frames)
    assert all(f.frame >= 0 for f in motion.morph_frames)


def test_write_vmd_is_sandboxed(workspace, motion, tmp_path):
    from mmd_mcp.security import SecurityError

    inside = workspace.workspace.root / "motions" / "ok.vmd"
    assert vmd_parser.write_vmd(motion, inside).exists()

    with pytest.raises(SecurityError):
        vmd_parser.write_vmd(motion, tmp_path / "escape.vmd")


# ---------------------------------------------------------------------------
# PMX
# ---------------------------------------------------------------------------


def test_pmx_parses_bones_and_morphs(pmx_bytes):
    model = pmx_parser.parse_pmx(pmx_bytes)
    assert model.name == "テストモデル"
    assert model.header.version == 2.0
    assert model.header.encoding == "utf-16-le"
    assert len(model.bones) == len(STANDARD_SKELETON)
    assert model.bone_by_name("左ひじ") is not None
    assert model.bone_by_name("左ひじ").parent_index == 6
    assert model.morph_names()[:3] == ["あ", "い", "う"]
    # 両目 sits highest at y=17.6, 全ての親 / つま先 lowest at y=0.
    assert model.height_estimate() == pytest.approx(17.6)


def test_pmx_bone_hierarchy_and_lengths(pmx_bytes):
    model = pmx_parser.parse_pmx(pmx_bytes)
    centre = model.bone_by_name("センター")
    # Legs hang off 下半身, not センター -- that is how a real MMD rig is built.
    assert [b.name for b in model.children_of(centre)] == ["上半身", "下半身"]
    # 左足 (0.9, 8) -> 左ひざ (0.9, 4.2)
    assert model.bone_length("左足", "左ひざ") == pytest.approx(3.8, abs=1e-4)


def test_pmx_utf8_flag_is_honoured():
    """The encoding byte in the globals block decides the text codec.

    Both PMX text encodings occur in the wild; picking the wrong one turns every
    bone name into mojibake and silently breaks bone matching.
    """
    utf16 = pmx_parser.parse_pmx(build_pmx())
    utf8 = pmx_parser.parse_pmx(build_pmx(encoding="utf-8"))

    assert utf16.header.encoding == "utf-16-le"
    assert utf8.header.encoding == "utf-8"
    assert utf8.name == utf16.name == "テストモデル"
    assert utf8.bone_names() == utf16.bone_names()


def test_pmx_rejects_pmd_with_a_helpful_message():
    with pytest.raises(ValueError, match="PMD"):
        pmx_parser.parse_pmx(b"Pmd\x00" + b"\x00" * 100)


def test_pmx_header_only_read_is_cheap(pmx_file):
    info = pmx_parser.read_pmx_header(pmx_file)
    assert info["name"] == "テストモデル"
    assert info["version"] == 2.0
    assert info["size_bytes"] == pmx_file.stat().st_size


def test_pmx_bones_only_skips_the_tail(pmx_file):
    model = pmx_parser.read_pmx(pmx_file, bones_only=True)
    assert len(model.bones) == len(STANDARD_SKELETON)
    assert model.rigidbody_count == 0


# ---------------------------------------------------------------------------
# PMM
# ---------------------------------------------------------------------------


def test_pmm_reads_the_model_table(pmm_file):
    project = pmm_parser.read_pmm(pmm_file)
    assert project.magic.startswith("Polygon Movie maker")
    assert (project.output_width, project.output_height) == (1920, 1080)
    assert project.model_count == 1
    assert project.models[0].path.endswith("miku.pmx")
    assert project.models[0].path_offset > 0


def test_pmm_patch_preserves_file_length_and_backs_up(workspace, tmp_path):
    target = workspace.workspace.root / "projects" / "p.pmm"
    original = build_pmm(["C:\\MMD\\Model\\miku.pmx"])
    target.write_bytes(original)

    result = pmm_parser.patch_pmm(
        target,
        output_size=(1280, 720),
        model_path_replacements={"C:\\MMD\\Model\\miku.pmx": "D:\\Models\\luka.pmx"},
    )

    assert result["changed"] is True
    assert result["backup"] is not None
    # Length-preserving: MMD's opaque tail offsets stay valid.
    assert target.stat().st_size == len(original)

    reloaded = pmm_parser.read_pmm(target)
    assert (reloaded.output_width, reloaded.output_height) == (1280, 720)
    assert reloaded.models[0].path == "D:\\Models\\luka.pmx"


def test_pmm_patch_refuses_an_oversized_path(workspace):
    target = workspace.workspace.root / "projects" / "q.pmm"
    target.write_bytes(build_pmm(["C:\\MMD\\Model\\miku.pmx"]))
    with pytest.raises(ValueError, match="too long"):
        pmm_parser.patch_pmm(
            target,
            model_path_replacements={"C:\\MMD\\Model\\miku.pmx": "D:\\" + "x" * 300 + ".pmx"},
        )


def test_pmm_no_op_patch_does_not_write_a_backup(workspace):
    target = workspace.workspace.root / "projects" / "r.pmm"
    target.write_bytes(build_pmm(["C:\\MMD\\Model\\miku.pmx"]))
    result = pmm_parser.patch_pmm(target)
    assert result == {"changed": False, "changes": [], "backup": None, "path": str(target)}


def test_pmm_rejects_a_non_pmm_file():
    with pytest.raises(ValueError, match="[Nn]ot a PMM"):
        pmm_parser.parse_pmm(b"random bytes" * 20)
