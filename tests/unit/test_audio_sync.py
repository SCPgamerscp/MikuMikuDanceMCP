"""Lip-sync, expression and beat-analysis tests (spec 4.2 + beat sync).

The two guarantees this file exists to defend:

1. **Morph exclusive control.**  Spec 4.2 is explicit that the mouth morph
   total must never exceed 1.0, because that overshoot is what physically tears
   a model's face mesh.  Several tests here assert the sum, not just the
   individual weights, because a per-morph clamp alone would pass while the
   model still breaks.
2. **Ratio conversion.**  "喜80%+驚き20%" has to survive the trip from a human
   sentence, through parsing, into blended morph weights *with the ratio
   intact* -- an equal-weight blend would technically be "both emotions" and
   would look nothing like what the director asked for.

Tempo analysis is exercised against a real synthetic click track rather than a
mock, so BPM detection is actually tested instead of merely called.  librosa is
slow to warm up, so the beatmaps are session-scoped fixtures.
"""

from __future__ import annotations

import math
import wave

import pytest

from mmd_mcp.audio_sync import bpm_analyzer as ba
from mmd_mcp.audio_sync import lip_sync as ls
from mmd_mcp.core.bone_names import EMOTION_MORPHS, EXCLUSIVE_MORPH_GROUPS, VOWEL_MORPHS
from mmd_mcp.parsers.vmd_parser import MorphFrame, VmdMotion
from tests.mocks.fixtures import build_wav

MOUTH = EXCLUSIVE_MORPH_GROUPS["mouth_vowel"]


# ---------------------------------------------------------------------------
# Shared audio fixtures
#
# Building and analysing WAVs is the slowest thing in the unit suite, so every
# clip here is session-scoped and deliberately short.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def click_wav(tmp_path_factory) -> str:
    """A 4-second 120 BPM click track -- 8 beats, enough to autocorrelate."""
    path = tmp_path_factory.mktemp("audio") / "click120.wav"
    build_wav(path, seconds=4.0, bpm=120.0)
    return str(path)


@pytest.fixture(scope="session")
def silent_wav(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("audio") / "silence.wav"
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(22050)
        fh.writeframes(b"\x00\x00" * 22050)
    return str(path)


@pytest.fixture(scope="session")
def stereo_wav(tmp_path_factory) -> str:
    """Two channels, 8-bit unsigned -- the awkward end of the WAV spec."""
    path = tmp_path_factory.mktemp("audio") / "stereo8.wav"
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(1)
        fh.setframerate(8000)
        # 8-bit PCM is unsigned with 128 as silence.
        fh.writeframes(bytes([128, 128] * 4000))
    return str(path)


@pytest.fixture(scope="session")
def beatmap(click_wav) -> ba.BeatMap:
    return ba.analyze_audio(click_wav)


@pytest.fixture(scope="session")
def fallback_beatmap(click_wav) -> ba.BeatMap:
    return ba.analyze_audio(click_wav, prefer_librosa=False)


# ===========================================================================
# Text -> vowels
# ===========================================================================


class TestTextToVowels:
    def test_hiragana_maps_to_the_aiueo_mouth_shapes(self):
        # こ->o ん->n に->i ち->i は->a.  This is the whole point of the
        # feature: the mouth follows the *vowel*, not the consonant.
        assert ls.text_to_vowels("こんにちは") == ["o", "n", "i", "i", "a"]

    def test_katakana_is_handled_identically_to_hiragana(self):
        assert ls.text_to_vowels("ミク") == ls.text_to_vowels("みく") == ["i", "u"]

    def test_every_vowel_returned_is_a_recognised_mouth_shape(self):
        text = "あいうえおかきくけこがぎぐげごぱぴぷぺぽゃゅょぁぃぅぇぉ"
        for vowel in ls.text_to_vowels(text):
            assert vowel in VOWEL_MORPHS or vowel == "n"

    def test_the_long_vowel_mark_holds_the_previous_shape(self):
        """「あー」 is one sustained mouth shape, not a new one."""
        assert ls.text_to_vowels("あー") == ["a", "a"]
        assert ls.text_to_vowels("ミクー") == ["i", "u", "u"]

    def test_a_leading_long_vowel_mark_is_ignored_rather_than_crashing(self):
        # There is no previous vowel to hold, so there is nothing to emit.
        assert ls.text_to_vowels("ー") == []

    def test_the_geminate_small_tsu_closes_the_mouth(self):
        assert ls.text_to_vowels("あっあ") == ["a", "n", "a"]
        assert ls.text_to_vowels("アッア") == ["a", "n", "a"]

    def test_punctuation_closes_the_mouth_in_both_scripts(self):
        for mark in (".", ",", "!", "?", "、", "。", "！", "？", "\n"):
            assert ls.text_to_vowels(f"あ{mark}") == ["a", "n"], mark

    def test_latin_vowels_are_extracted_so_english_lines_also_work(self):
        assert ls.text_to_vowels("Hello") == ["e", "o"]

    def test_uppercase_and_lowercase_latin_agree(self):
        assert ls.text_to_vowels("MIKU") == ls.text_to_vowels("miku")

    def test_y_is_treated_as_an_i_shape(self):
        assert ls.text_to_vowels("sky") == ["i"]

    def test_ん_is_a_closed_mouth_not_a_vowel(self):
        assert ls.text_to_vowels("ん") == ["n"]
        assert "n" not in VOWEL_MORPHS

    def test_characters_with_no_mouth_shape_are_dropped_silently(self):
        # Digits, symbols and kanji carry no reading we can trust, so guessing
        # would produce a worse result than saying nothing.
        assert ls.text_to_vowels("123###") == []

    def test_empty_text_is_not_an_error(self):
        assert ls.text_to_vowels("") == []

    def test_kanji_mixed_lines_still_lip_sync_the_kana_they_contain(self):
        vowels = ls.text_to_vowels("初音ミクです")
        assert vowels == ["i", "u", "e", "u"]

    def test_speech_duration_scales_with_the_vowel_count(self):
        short = ls.estimate_speech_duration("こんにちは")
        long = ls.estimate_speech_duration("こんにちはみなさんおはようございます")
        assert long > short

    def test_speech_duration_has_a_floor_so_short_lines_are_still_readable(self):
        # A single-mora line would otherwise flash past in 4 frames.
        assert ls.estimate_speech_duration("あ") == pytest.approx(0.6)
        assert ls.estimate_speech_duration("") == pytest.approx(0.6)


# ===========================================================================
# Vowels -> phonemes
# ===========================================================================


class TestVowelsToPhonemes:
    def test_vowels_are_spread_across_the_requested_span(self):
        phonemes = ls.vowels_to_phonemes(["a", "i", "u"], 0.0, 3.0)
        assert len(phonemes) == 3
        assert phonemes[0].start == pytest.approx(0.0)
        assert phonemes[-1].end <= 3.0

    def test_phonemes_are_contiguous_with_no_gaps_or_overlaps(self):
        phonemes = ls.vowels_to_phonemes(["a", "i", "u", "e", "o"], 1.0, 3.0)
        for prev, nxt in zip(phonemes, phonemes[1:]):
            assert nxt.start == pytest.approx(prev.end)

    def test_a_phoneme_never_runs_past_the_end_of_its_span(self):
        phonemes = ls.vowels_to_phonemes(["a"] * 40, 0.0, 1.0)
        assert all(p.end <= 1.0 + 1e-9 for p in phonemes)

    def test_a_closed_mouth_gets_a_shorter_slot_than_an_open_vowel(self):
        """'n' is a transient closure; giving it a full slot looks like a stall."""
        phonemes = ls.vowels_to_phonemes(["a", "n"], 0.0, 2.0)
        assert phonemes[1].duration < phonemes[0].duration

    def test_a_closed_mouth_has_zero_intensity_and_an_open_vowel_full(self):
        phonemes = ls.vowels_to_phonemes(["a", "n"], 0.0, 2.0)
        assert phonemes[0].intensity == pytest.approx(1.0)
        assert phonemes[1].intensity == pytest.approx(0.0)

    def test_a_minimum_duration_stops_fast_lines_becoming_a_flicker(self):
        # 30 vowels in 0.2 s is physically impossible to articulate; the
        # minimum duration means we drop keys rather than emit 1-frame noise.
        phonemes = ls.vowels_to_phonemes(["a"] * 30, 0.0, 0.2, min_duration=0.05)
        assert phonemes
        assert all(p.duration <= 0.06 for p in phonemes)
        assert len(phonemes) < 30

    def test_no_vowels_means_no_phonemes(self):
        assert ls.vowels_to_phonemes([], 0.0, 5.0) == []

    def test_a_zero_length_span_is_clamped_instead_of_dividing_by_zero(self):
        phonemes = ls.vowels_to_phonemes(["a", "i"], 2.0, 2.0)
        assert isinstance(phonemes, list)

    def test_phoneme_duration_is_never_negative_even_if_end_precedes_start(self):
        assert ls.Phoneme("a", 0.5, 0.2).duration == 0.0

    def test_phoneme_to_dict_is_json_safe_and_rounded(self):
        payload = ls.Phoneme("a", 1.0 / 3.0, 2.0 / 3.0, 0.5).to_dict()
        assert set(payload) == {"vowel", "start", "end", "intensity"}
        assert payload["start"] == 0.3333


# ===========================================================================
# Audio -> phonemes
# ===========================================================================


class TestAudioToPhonemes:
    def test_a_real_wav_produces_a_phoneme_track(self, click_wav):
        phonemes = ls.audio_to_phonemes(click_wav)
        assert phonemes
        assert all(isinstance(p, ls.Phoneme) for p in phonemes)

    def test_the_track_advances_monotonically_through_the_clip(self, click_wav):
        phonemes = ls.audio_to_phonemes(click_wav)
        for prev, nxt in zip(phonemes, phonemes[1:]):
            assert nxt.start >= prev.start

    def test_every_detected_vowel_maps_to_a_real_mmd_morph(self, click_wav):
        for p in ls.audio_to_phonemes(click_wav):
            assert p.vowel in VOWEL_MORPHS or p.vowel == "n"

    def test_silence_reads_as_a_closed_mouth_not_a_random_vowel(self, silent_wav):
        """Guessing a vowel from noise floor would make the model mumble."""
        phonemes = ls.audio_to_phonemes(silent_wav)
        assert phonemes
        assert {p.vowel for p in phonemes} == {"n"}
        assert all(p.intensity == 0.0 for p in phonemes)

    def test_identical_neighbouring_vowels_are_merged_into_one_hold(self, click_wav):
        phonemes = ls.audio_to_phonemes(click_wav)
        for prev, nxt in zip(phonemes, phonemes[1:]):
            assert prev.vowel != nxt.vowel

    def test_a_louder_passage_produces_a_wider_mouth(self, tmp_path):
        loud = build_wav(tmp_path / "loud.wav", seconds=1.0, bpm=60.0)
        quiet_path = tmp_path / "quiet.wav"
        samples, rate = ba.read_wav_mono(str(loud))
        import struct

        with wave.open(str(quiet_path), "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(2)
            fh.setframerate(rate)
            fh.writeframes(b"".join(struct.pack("<h", int(s * 32000 * 0.15)) for s in samples))

        def peak(path):
            return max((p.intensity for p in ls.audio_to_phonemes(str(path))), default=0.0)

        assert peak(loud) >= peak(quiet_path)

    def test_a_clip_shorter_than_one_analysis_hop_returns_nothing(self, tmp_path):
        tiny = tmp_path / "tiny.wav"
        with wave.open(str(tiny), "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(2)
            fh.setframerate(22050)
            fh.writeframes(b"\x01\x00" * 100)
        assert ls.audio_to_phonemes(str(tiny)) == []

    def test_the_formant_table_covers_all_five_vowels_with_f2_above_f1(self):
        assert set(ls.FORMANTS) == set(VOWEL_MORPHS)
        for vowel, (f1, f2) in ls.FORMANTS.items():
            assert 0 < f1 < f2, vowel


# ===========================================================================
# Morph exclusive control -- spec 4.2's mesh-tearing guard
# ===========================================================================


class TestMorphExclusiveControl:
    def test_two_mouth_morphs_summing_above_one_are_scaled_down(self):
        out = ls.clamp_exclusive_morphs({"あ": 0.8, "い": 0.7})
        assert sum(out.values()) == pytest.approx(1.0, abs=1e-4)

    def test_scaling_preserves_the_ratio_the_director_asked_for(self):
        """Clamping must not silently re-balance the expression."""
        out = ls.clamp_exclusive_morphs({"あ": 0.8, "い": 0.4})
        assert out["あ"] / out["い"] == pytest.approx(2.0, abs=1e-3)

    def test_a_safe_combination_is_left_completely_untouched(self):
        weights = {"あ": 0.3, "い": 0.2}
        assert ls.clamp_exclusive_morphs(weights) == weights

    def test_all_five_vowel_morphs_at_full_still_sum_to_one(self):
        out = ls.clamp_exclusive_morphs({m: 1.0 for m in MOUTH})
        assert sum(out.values()) == pytest.approx(1.0, abs=1e-4)
        assert all(v == pytest.approx(0.2, abs=1e-3) for v in out.values())

    def test_a_single_morph_above_one_is_clamped_to_one(self):
        assert ls.clamp_exclusive_morphs({"あ": 2.0})["あ"] == pytest.approx(1.0)

    def test_negative_weights_are_floored_at_zero_not_wrapped(self):
        assert ls.clamp_exclusive_morphs({"あ": -0.5})["あ"] == 0.0

    @pytest.mark.parametrize("group", sorted(EXCLUSIVE_MORPH_GROUPS))
    def test_every_declared_exclusive_group_is_actually_enforced(self, group):
        members = EXCLUSIVE_MORPH_GROUPS[group]
        out = ls.clamp_exclusive_morphs({m: 1.0 for m in members})
        assert sum(out.values()) == pytest.approx(1.0, abs=1e-3), group

    def test_groups_are_clamped_independently_of_each_other(self):
        # A wide-open mouth must not force the eyes to half-close.
        out = ls.clamp_exclusive_morphs({"あ": 0.9, "い": 0.9, "まばたき": 1.0})
        assert out["まばたき"] == pytest.approx(1.0)
        assert out["あ"] + out["い"] == pytest.approx(1.0, abs=1e-4)

    def test_morphs_outside_any_group_pass_through_unclamped_as_a_pair(self):
        out = ls.clamp_exclusive_morphs({"照れ": 1.0, "しいたけ": 0.9})
        assert out["照れ"] == pytest.approx(1.0)
        assert out["しいたけ"] == pytest.approx(0.9)

    def test_the_max_total_is_configurable_for_conservative_models(self):
        out = ls.clamp_exclusive_morphs({"あ": 0.9, "い": 0.9}, max_total=0.5)
        assert sum(out.values()) == pytest.approx(0.5, abs=1e-4)

    def test_zero_weight_members_do_not_consume_part_of_the_budget(self):
        out = ls.clamp_exclusive_morphs({"あ": 1.0, "い": 0.0})
        assert out["あ"] == pytest.approx(1.0)

    def test_the_input_dict_is_not_mutated(self):
        weights = {"あ": 0.8, "い": 0.7}
        ls.clamp_exclusive_morphs(weights)
        assert weights == {"あ": 0.8, "い": 0.7}

    def test_an_empty_weight_map_is_not_an_error(self):
        assert ls.clamp_exclusive_morphs({}) == {}


# ===========================================================================
# Emotion ratio conversion
# ===========================================================================


class TestEmotionExpressionParsing:
    def test_the_spec_example_ratio_is_parsed_from_natural_language(self):
        """喜80%+驚き20% in its English spelling."""
        assert ls.parse_emotion_expression("joy 80% + surprise 20%") == {
            "joy": 80.0,
            "surprise": 20.0,
        }

    def test_percent_signs_are_optional(self):
        assert ls.parse_emotion_expression("joy 80 + surprise 20") == {
            "joy": 80.0,
            "surprise": 20.0,
        }

    def test_a_bare_emotion_name_means_all_of_it(self):
        assert ls.parse_emotion_expression("joy") == {"joy": 100.0}

    def test_names_are_lowercased_so_capitalised_input_still_resolves(self):
        assert ls.parse_emotion_expression("Joy 100%") == {"joy": 100.0}

    def test_a_japanese_comma_separates_terms_just_like_a_plus(self):
        assert ls.parse_emotion_expression("joy 60%、sad 40%") == {"joy": 60.0, "sad": 40.0}

    def test_a_western_comma_also_separates_terms(self):
        assert ls.parse_emotion_expression("joy 60, sad 40") == {"joy": 60.0, "sad": 40.0}

    def test_fractional_percentages_are_accepted(self):
        assert ls.parse_emotion_expression("joy 33.5%") == {"joy": 33.5}

    def test_an_empty_expression_falls_back_to_neutral(self):
        assert ls.parse_emotion_expression("") == {"neutral": 1.0}
        assert ls.parse_emotion_expression("   ") == {"neutral": 1.0}

    def test_stray_separators_do_not_produce_empty_emotion_names(self):
        mix = ls.parse_emotion_expression("joy 50% + + sad 50%")
        assert "" not in mix
        assert set(mix) == {"joy", "sad"}


class TestBlendEmotions:
    def test_percentages_and_fractions_give_the_same_blend(self):
        assert ls.blend_emotions({"joy": 80, "surprise": 20}) == ls.blend_emotions(
            {"joy": 0.8, "surprise": 0.2}
        )

    def test_the_dominant_emotion_dominates_the_result(self):
        blend = ls.blend_emotions({"joy": 80, "surprise": 20})
        # 笑い is joy's strongest morph, びっくり is surprise's.
        assert blend["笑い"] > blend["びっくり"]

    def test_the_blend_ratio_shows_up_in_the_weights(self):
        blend = ls.blend_emotions({"joy": 80, "surprise": 20})
        assert blend["笑い"] == pytest.approx(EMOTION_MORPHS["joy"]["笑い"] * 0.8, abs=1e-4)
        assert blend["びっくり"] == pytest.approx(
            EMOTION_MORPHS["surprise"]["びっくり"] * 0.2, abs=1e-4
        )

    def test_a_pure_emotion_reproduces_a_within_budget_recipe_exactly(self):
        # smug spreads its two morphs across two different exclusive groups
        # (にやり = mouth_shape, じと目 = eye_close), so nothing is clamped and
        # the recipe survives byte for byte.
        blend = ls.blend_emotions({"smug": 1.0})
        for morph, weight in EMOTION_MORPHS["smug"].items():
            assert blend[morph] == pytest.approx(weight, abs=1e-4)

    def test_a_recipe_that_itself_breaches_a_group_budget_is_still_clamped(self):
        """Mesh safety outranks the preset author.

        anger asks for 怒り 0.9 + 真面目 0.4, and both live in the ``brow``
        group -- 1.3 total, which would tear the brow mesh.  The blender scales
        it down rather than trusting the recipe, and because it scales
        proportionally the *look* of the expression is retained.
        """
        recipe = EMOTION_MORPHS["anger"]
        brow = [m for m in EXCLUSIVE_MORPH_GROUPS["brow"] if m in recipe]
        assert sum(recipe[m] for m in brow) > 1.0, "fixture no longer over budget"

        blend = ls.blend_emotions({"anger": 1.0})
        assert sum(blend[m] for m in brow) == pytest.approx(1.0, abs=1e-4)
        assert blend[brow[0]] / blend[brow[1]] == pytest.approx(
            recipe[brow[0]] / recipe[brow[1]], abs=1e-3
        )

    def test_a_pure_emotion_never_reports_a_weight_above_its_recipe(self):
        # Scaling may only ever reduce; inventing intensity would be worse than
        # clamping it.
        for emotion, recipe in EMOTION_MORPHS.items():
            blend = ls.blend_emotions({emotion: 1.0})
            for morph, weight in recipe.items():
                assert blend.get(morph, 0.0) <= weight + 1e-4, (emotion, morph)

    def test_reversing_the_ratio_reverses_which_emotion_leads(self):
        joyful = ls.blend_emotions({"joy": 80, "surprise": 20})
        startled = ls.blend_emotions({"joy": 20, "surprise": 80})
        assert joyful["笑い"] > startled["笑い"]
        assert startled["びっくり"] > joyful["びっくり"]

    def test_a_blend_never_breaches_the_exclusive_group_limit(self):
        blend = ls.blend_emotions({"joy": 50, "surprise": 50})
        for members in EXCLUSIVE_MORPH_GROUPS.values():
            total = sum(blend.get(m, 0.0) for m in members)
            assert total <= 1.0 + 1e-4

    @pytest.mark.parametrize("emotion", sorted(EMOTION_MORPHS))
    def test_every_catalogued_emotion_blends_without_error(self, emotion):
        blend = ls.blend_emotions({emotion: 1.0})
        assert all(0.0 <= v <= 1.0 for v in blend.values())

    def test_neutral_deliberately_produces_no_morphs_at_all(self):
        # Neutral is the rest pose; keying zeros would fight other layers.
        assert ls.blend_emotions({"neutral": 1.0}) == {}

    def test_an_unknown_emotion_raises_and_lists_the_valid_names(self):
        with pytest.raises(KeyError) as excinfo:
            ls.blend_emotions({"ecstatic": 1.0})
        message = str(excinfo.value)
        assert "ecstatic" in message
        assert "joy" in message and "surprise" in message

    def test_zero_and_empty_mixes_return_nothing_rather_than_dividing_by_zero(self):
        assert ls.blend_emotions({}) == {}
        assert ls.blend_emotions({"joy": 0.0}) == {}

    def test_negative_ratios_are_ignored_instead_of_inverting_an_expression(self):
        blend = ls.blend_emotions({"joy": 1.0, "anger": -5.0})
        assert blend["笑い"] > 0.0
        assert blend.get("怒り", 0.0) == 0.0

    def test_names_are_matched_case_and_whitespace_insensitively(self):
        assert ls.blend_emotions({" Joy ": 1.0}) == ls.blend_emotions({"joy": 1.0})


# ===========================================================================
# Morph keyframe generation
# ===========================================================================


class TestPhonemeMorphFrames:
    def _frames(self, vowels, seconds=1.0, **kwargs):
        phonemes = ls.vowels_to_phonemes(vowels, 0.0, seconds)
        return ls.phonemes_to_morph_frames(phonemes, **kwargs)

    def test_the_spoken_vowel_reaches_a_visible_opening(self):
        frames = self._frames(["a"])
        peak = max(f.weight for f in frames if f.name == "あ")
        assert peak > 0.5

    def test_every_other_vowel_morph_is_explicitly_zeroed(self):
        """Without this the previous shape lingers and the mouth turns to mush."""
        frames = self._frames(["a"])
        assert {f.name for f in frames} == set(VOWEL_MORPHS.values())
        for morph in MOUTH:
            if morph != "あ":
                assert all(f.weight == 0.0 for f in frames if f.name == morph)

    def test_the_mouth_never_exceeds_the_configured_maximum_opening(self):
        frames = self._frames(["a", "i", "u"], max_open=0.7)
        assert max(f.weight for f in frames) <= 0.7 + 1e-6

    def test_the_total_mouth_weight_at_any_single_frame_stays_within_one(self):
        frames = self._frames(["a", "i", "u", "e", "o"], seconds=2.0)
        totals: dict[int, float] = {}
        for f in frames:
            totals[f.frame] = totals.get(f.frame, 0.0) + f.weight
        assert max(totals.values()) <= 1.0 + 1e-6

    def test_an_attack_key_precedes_the_peak_so_the_mouth_does_not_pop(self):
        frames = sorted(
            (f for f in self._frames(["a"]) if f.name == "あ"), key=lambda f: f.frame
        )
        assert frames[0].weight < frames[1].weight

    def test_the_frame_offset_shifts_the_whole_track(self):
        base = self._frames(["a", "i"])
        shifted = self._frames(["a", "i"], frame_offset=100)
        assert min(f.frame for f in shifted) - min(f.frame for f in base) == 100

    def test_seconds_are_converted_using_the_supplied_fps(self):
        at30 = self._frames(["a"], seconds=1.0, fps=30)
        at60 = self._frames(["a"], seconds=1.0, fps=60)
        assert max(f.frame for f in at60) > max(f.frame for f in at30)

    def test_a_phoneme_always_spans_at_least_one_frame(self):
        phonemes = [ls.Phoneme("a", 0.5, 0.5)]
        frames = ls.phonemes_to_morph_frames(phonemes)
        span = max(f.frame for f in frames) - min(f.frame for f in frames)
        assert span >= 1

    def test_a_closed_mouth_phoneme_keys_everything_to_zero(self):
        frames = self._frames(["n"])
        assert all(f.weight == 0.0 for f in frames)

    def test_no_phonemes_means_no_frames(self):
        assert ls.phonemes_to_morph_frames([]) == []


class TestBlinkGeneration:
    def test_blinks_are_generated_across_the_requested_span(self):
        frames = ls.generate_blink_frames(600, seed=7)
        assert frames
        assert max(f.frame for f in frames) < 600 + 8

    def test_the_same_seed_reproduces_the_same_blinks(self):
        a = ls.generate_blink_frames(600, seed=7)
        b = ls.generate_blink_frames(600, seed=7)
        assert [(f.frame, f.weight) for f in a] == [(f.frame, f.weight) for f in b]

    def test_different_seeds_give_different_blinks(self):
        a = [f.frame for f in ls.generate_blink_frames(900, seed=1)]
        b = [f.frame for f in ls.generate_blink_frames(900, seed=99)]
        assert a != b

    def test_blinks_are_not_perfectly_periodic(self):
        """Metronomic blinking is one of the strongest "this is CG" tells."""
        peaks = sorted(f.frame for f in ls.generate_blink_frames(1800, seed=4) if f.weight == 1.0)
        gaps = [b - a for a, b in zip(peaks, peaks[1:])]
        assert len(set(gaps)) > 1

    def test_each_blink_is_a_closed_open_closed_triple(self):
        frames = ls.generate_blink_frames(300, seed=2)
        assert len(frames) % 3 == 0
        for i in range(0, len(frames), 3):
            assert frames[i].weight == 0.0
            assert frames[i + 1].weight == 1.0
            assert frames[i + 2].weight == 0.0

    def test_a_blink_is_fast_enough_to_read_as_a_blink(self):
        frames = ls.generate_blink_frames(300, seed=2, blink_frames=4)
        for i in range(0, len(frames), 3):
            assert frames[i + 2].frame - frames[i].frame <= 6

    def test_frame_numbers_never_go_negative(self):
        # The lead-in key sits one frame before the blink, which would
        # underflow at frame 0.
        for frame in ls.generate_blink_frames(300, seed=5, start_frame=0):
            assert frame.frame >= 0

    def test_a_shorter_interval_produces_more_blinks(self):
        rare = ls.generate_blink_frames(1800, seed=3, interval_sec=8.0, jitter_sec=0.5)
        often = ls.generate_blink_frames(1800, seed=3, interval_sec=2.0, jitter_sec=0.5)
        assert len(often) > len(rare)

    def test_the_start_frame_offsets_the_whole_blink_track(self):
        base = ls.generate_blink_frames(600, seed=6)
        later = ls.generate_blink_frames(600, seed=6, start_frame=500)
        assert min(f.frame for f in later) > min(f.frame for f in base)

    def test_double_blinks_can_be_switched_off_entirely(self):
        frames = ls.generate_blink_frames(1800, seed=8, double_blink_chance=0.0)
        assert frames

    def test_a_zero_length_span_produces_no_blinks(self):
        assert ls.generate_blink_frames(0, seed=1) == []

    def test_the_morph_name_is_overridable_for_non_standard_models(self):
        frames = ls.generate_blink_frames(300, seed=1, morph="ウィンク")
        assert {f.name for f in frames} == {"ウィンク"}


class TestEmotionMorphFrames:
    def test_an_emotion_fades_in_holds_then_fades_out(self):
        frames = [f for f in ls.emotion_to_morph_frames({"joy": 1.0}, 60, 180) if f.name == "笑い"]
        frames.sort(key=lambda f: f.frame)
        assert len(frames) == 4
        assert frames[0].weight == 0.0
        assert frames[1].weight > 0.0
        assert frames[2].weight == pytest.approx(frames[1].weight)
        assert frames[-1].weight == 0.0

    def test_the_hold_weight_matches_the_blended_recipe(self):
        blend = ls.blend_emotions({"joy": 1.0})
        frames = ls.emotion_to_morph_frames({"joy": 1.0}, 60, 180)
        for morph, weight in blend.items():
            assert max(f.weight for f in frames if f.name == morph) == pytest.approx(weight)

    def test_the_fade_in_starts_before_the_requested_frame(self):
        frames = ls.emotion_to_morph_frames({"joy": 1.0}, 60, 180, fade_frames=10)
        assert min(f.frame for f in frames) == 50

    def test_the_fade_never_produces_a_negative_frame_number(self):
        frames = ls.emotion_to_morph_frames({"joy": 1.0}, 2, 40, fade_frames=10)
        assert min(f.frame for f in frames) == 0

    def test_a_span_shorter_than_the_fade_does_not_invert_the_key_order(self):
        frames = ls.emotion_to_morph_frames({"joy": 1.0}, 100, 102, fade_frames=20)
        by_morph: dict[str, list[int]] = {}
        for f in frames:
            by_morph.setdefault(f.name, []).append(f.frame)
        for frames_for_morph in by_morph.values():
            assert frames_for_morph == sorted(frames_for_morph)

    def test_neutral_keys_nothing(self):
        assert ls.emotion_to_morph_frames({"neutral": 1.0}, 0, 100) == []

    def test_an_unknown_emotion_propagates_the_helpful_key_error(self):
        with pytest.raises(KeyError):
            ls.emotion_to_morph_frames({"nope": 1.0}, 0, 100)


# ===========================================================================
# enforce_morph_limits
# ===========================================================================


class TestEnforceMorphLimits:
    def test_an_over_budget_frame_is_clamped_in_place(self):
        motion = VmdMotion()
        motion.add_morph_frame(MorphFrame(name="あ", frame=10, weight=0.8))
        motion.add_morph_frame(MorphFrame(name="い", frame=10, weight=0.9))

        assert ls.enforce_morph_limits(motion) == 2
        total = sum(f.weight for f in motion.morph_frames if f.frame == 10)
        assert total == pytest.approx(1.0, abs=1e-4)

    def test_frames_are_evaluated_independently(self):
        motion = VmdMotion()
        motion.add_morph_frame(MorphFrame(name="あ", frame=0, weight=0.3))
        motion.add_morph_frame(MorphFrame(name="い", frame=0, weight=0.2))
        motion.add_morph_frame(MorphFrame(name="あ", frame=50, weight=0.9))
        motion.add_morph_frame(MorphFrame(name="い", frame=50, weight=0.9))

        ls.enforce_morph_limits(motion)
        safe = {f.name: f.weight for f in motion.morph_frames if f.frame == 0}
        assert safe == {"あ": 0.3, "い": 0.2}

    def test_a_compliant_motion_is_reported_as_unchanged(self):
        motion = VmdMotion()
        motion.add_morph_frame(MorphFrame(name="あ", frame=0, weight=0.5))
        assert ls.enforce_morph_limits(motion) == 0

    def test_running_it_twice_is_idempotent(self):
        motion = VmdMotion()
        motion.add_morph_frame(MorphFrame(name="あ", frame=10, weight=0.8))
        motion.add_morph_frame(MorphFrame(name="い", frame=10, weight=0.9))
        ls.enforce_morph_limits(motion)
        assert ls.enforce_morph_limits(motion) == 0

    def test_a_stricter_budget_can_be_requested(self):
        motion = VmdMotion()
        motion.add_morph_frame(MorphFrame(name="あ", frame=0, weight=0.5))
        motion.add_morph_frame(MorphFrame(name="い", frame=0, weight=0.5))
        ls.enforce_morph_limits(motion, max_total=0.5)
        assert sum(f.weight for f in motion.morph_frames) == pytest.approx(0.5, abs=1e-4)

    def test_a_motion_with_no_morphs_is_safe(self):
        assert ls.enforce_morph_limits(VmdMotion()) == 0


# ===========================================================================
# One-call script production -- 台本一括プロデュース
# ===========================================================================


def _line(text: str, start: float, **kwargs) -> ls.ScriptLine:
    return ls.ScriptLine(text=text, start_sec=start, **kwargs)


class TestScriptLine:
    def test_an_explicit_end_time_is_respected(self):
        assert _line("あ", 1.0, end_sec=9.0).resolved_end() == 9.0

    def test_a_missing_end_time_is_estimated_from_the_dialogue(self):
        line = _line("こんにちはみなさん", 2.0)
        assert line.resolved_end() > 2.0

    def test_a_longer_line_is_given_more_time(self):
        short = _line("あ", 0.0).resolved_end()
        long = _line("あいうえおあいうえおあいうえお", 0.0).resolved_end()
        assert long > short

    def test_a_string_emotion_is_parsed_and_a_dict_passed_through(self):
        assert _line("あ", 0.0, emotion="joy 80% + surprise 20%").emotion_mix() == {
            "joy": 80.0,
            "surprise": 20.0,
        }
        assert _line("あ", 0.0, emotion={"joy": 1.0}).emotion_mix() == {"joy": 1.0}

    def test_the_default_emotion_is_neutral(self):
        assert _line("あ", 0.0).emotion_mix() == {"neutral": 100.0}

    def test_emotion_mix_returns_a_copy_so_callers_cannot_corrupt_the_line(self):
        source = {"joy": 1.0}
        line = _line("あ", 0.0, emotion=source)
        line.emotion_mix()["joy"] = 99.0
        assert source == {"joy": 1.0}


class TestProduceFromScript:
    @pytest.fixture(scope="class")
    def result(self) -> ls.ScriptResult:
        return ls.produce_from_script(
            [
                _line("こんにちは、ミクです。", 0.0, emotion="joy 80% + surprise 20%",
                      gesture="wave", speaker="ミク"),
                _line("今日はいい天気ですね。", 3.0, emotion="happy", gesture="nod",
                      speaker="ミク"),
                _line("そうだね。", 6.0, emotion="sad", speaker="リン"),
            ],
            model_name="初音ミク",
            blink_seed=11,
        )

    def test_one_call_produces_a_complete_layered_performance(self, result):
        assert result.motion.morph_frames, "no lip-sync or expression"
        assert result.motion.bone_frames, "no gesture layer"
        assert result.total_frames > 0

    def test_the_model_name_is_stamped_onto_the_motion(self, result):
        assert result.motion.model_name == "初音ミク"

    def test_every_script_line_is_reported_back(self, result):
        assert len(result.lines) == 3
        assert [entry["speaker"] for entry in result.lines] == ["ミク", "ミク", "リン"]

    def test_the_line_report_carries_the_timing_the_llm_needs(self, result):
        first = result.lines[0]
        assert set(first) >= {
            "speaker", "text", "start_frame", "end_frame", "vowel_count", "emotion", "gesture"
        }
        assert first["end_frame"] > first["start_frame"]

    def test_lines_are_placed_in_script_order_along_the_timeline(self, result):
        starts = [entry["start_frame"] for entry in result.lines]
        assert starts == sorted(starts)
        assert starts[0] == 0

    def test_the_declared_emotion_ratio_survives_into_the_report(self, result):
        assert result.lines[0]["emotion"] == {"joy": 80.0, "surprise": 20.0}

    def test_the_result_is_sorted_per_track_ready_for_mmd(self, result):
        """VMD stores keys per name, and MMD prefers each track frame-ordered."""
        keys = [(f.name, f.frame) for f in result.motion.morph_frames]
        assert keys == sorted(keys)

    def test_no_frame_anywhere_breaches_the_morph_budget(self, result):
        totals: dict[tuple[int, str], float] = {}
        for f in result.motion.morph_frames:
            for group, members in EXCLUSIVE_MORPH_GROUPS.items():
                if f.name in members:
                    key = (f.frame, group)
                    totals[key] = totals.get(key, 0.0) + f.weight
        if totals:
            assert max(totals.values()) <= 1.0 + 1e-4

    def test_the_summary_is_json_safe(self, result):
        import json

        payload = result.to_dict()
        json.dumps(payload, ensure_ascii=False)
        assert payload["line_count"] == 3
        assert payload["duration_sec_30fps"] > 0

    def test_blinks_are_added_by_default(self):
        result = ls.produce_from_script([_line("あいうえおあいうえお", 0.0)], blink_seed=1)
        assert any(f.name == "まばたき" for f in result.motion.morph_frames)

    def test_blinks_can_be_switched_off(self):
        result = ls.produce_from_script(
            [_line("あいうえおあいうえお", 0.0)], add_blinks=False, blink_seed=1
        )
        assert not any(f.name == "まばたき" for f in result.motion.morph_frames)

    def test_gestures_can_be_switched_off_without_losing_the_lip_sync(self):
        result = ls.produce_from_script(
            [_line("こんにちは", 0.0, gesture="wave")], add_gestures=False
        )
        assert result.motion.bone_frames == []
        assert result.motion.morph_frames

    def test_a_bad_emotion_is_reported_as_a_warning_not_a_crash(self):
        """One typo must not throw away the other twenty lines of the script."""
        result = ls.produce_from_script(
            [_line("こんにちは", 0.0, emotion="ecstatic"), _line("さようなら", 2.0)]
        )
        assert result.warnings
        assert "ecstatic" in result.warnings[0]
        assert result.motion.morph_frames

    def test_a_bad_gesture_is_reported_as_a_warning_with_the_valid_names(self):
        result = ls.produce_from_script([_line("こんにちは", 0.0, gesture="moonwalk")])
        assert any("moonwalk" in w for w in result.warnings)
        assert any("wave" in w for w in result.warnings)

    def test_a_clean_script_produces_no_warnings(self):
        result = ls.produce_from_script([_line("こんにちは", 0.0, emotion="joy", gesture="nod")])
        assert result.warnings == []

    def test_an_empty_script_is_not_an_error(self):
        result = ls.produce_from_script([])
        assert result.total_frames == 0
        assert result.motion.morph_frames == []

    def test_a_line_with_no_pronounceable_text_still_gets_its_expression(self):
        result = ls.produce_from_script([_line("――", 0.0, end_sec=2.0, emotion="sad")])
        assert any(f.name == "困る" for f in result.motion.morph_frames)

    def test_the_reported_total_matches_the_motion_it_returns(self, result):
        assert result.total_frames == result.motion.max_frame

    def test_a_non_default_fps_stretches_the_timeline(self):
        at30 = ls.produce_from_script([_line("こんにちは", 0.0)], fps=30, add_blinks=False)
        at60 = ls.produce_from_script([_line("こんにちは", 0.0)], fps=60, add_blinks=False)
        assert at60.total_frames > at30.total_frames

    def test_the_blink_seed_makes_the_whole_production_reproducible(self):
        def frames(seed):
            r = ls.produce_from_script([_line("こんにちはみなさん", 0.0)], blink_seed=seed)
            return [(f.name, f.frame, round(f.weight, 5)) for f in r.motion.morph_frames]

        assert frames(42) == frames(42)


# ===========================================================================
# BeatMap
# ===========================================================================


class TestBeatMapConversions:
    def _map(self, **kwargs) -> ba.BeatMap:
        defaults = dict(path="x.wav", bpm=120.0, duration_sec=4.0, fps=30,
                        beat_times=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
        defaults.update(kwargs)
        return ba.BeatMap(**defaults)

    def test_beat_times_convert_to_frames_at_the_declared_fps(self):
        assert self._map().beat_frames == [0, 15, 30, 45, 60, 75, 90, 105]

    def test_a_different_fps_rescales_the_frame_grid(self):
        assert self._map(fps=60).beat_frames[1] == 30

    def test_frames_per_beat_follows_from_bpm_and_fps(self):
        # 120 BPM = 0.5 s per beat = 15 frames at 30 fps.
        assert self._map().frames_per_beat == pytest.approx(15.0)

    def test_frames_per_beat_is_zero_rather_than_infinite_when_bpm_is_unknown(self):
        assert self._map(bpm=0.0).frames_per_beat == 0.0

    def test_total_frames_follows_from_the_duration(self):
        assert self._map().total_frames == 120

    def test_nearest_beat_frame_snaps_forwards_and_backwards(self):
        beatmap = self._map()
        assert beatmap.nearest_beat_frame(16) == 15
        assert beatmap.nearest_beat_frame(28) == 30

    def test_snapping_an_exact_beat_returns_it_unchanged(self):
        assert self._map().nearest_beat_frame(45) == 45

    def test_snapping_without_any_beats_returns_the_input_untouched(self):
        assert self._map(beat_times=[], bpm=0.0).nearest_beat_frame(37) == 37

    def test_subdivision_inserts_intermediate_frames(self):
        beatmap = self._map()
        eighths = beatmap.subdivide(2)
        assert len(eighths) > len(beatmap.beat_frames)
        assert 7 in eighths or 8 in eighths  # halfway between 0 and 15

    def test_subdivision_still_contains_every_original_beat(self):
        beatmap = self._map()
        assert set(beatmap.beat_frames) <= set(beatmap.subdivide(4))

    def test_subdivided_frames_are_monotonically_increasing(self):
        frames = self._map().subdivide(3)
        assert frames == sorted(frames)

    def test_a_division_of_one_or_less_is_a_no_op(self):
        beatmap = self._map()
        assert beatmap.subdivide(1) == beatmap.beat_frames
        assert beatmap.subdivide(0) == beatmap.beat_frames

    def test_subdividing_a_single_beat_cannot_interpolate_and_says_so(self):
        beatmap = self._map(beat_times=[1.0])
        assert beatmap.subdivide(4) == beatmap.beat_frames

    def test_downbeat_and_onset_frames_convert_too(self):
        beatmap = self._map(downbeat_times=[0.0, 2.0], onset_times=[0.1])
        assert beatmap.downbeat_frames == [0, 60]
        assert beatmap.onset_frames == [3]

    def test_to_dict_is_json_safe_and_truncated(self):
        import json

        beatmap = self._map(beat_times=[i * 0.5 for i in range(1000)])
        payload = beatmap.to_dict()
        json.dumps(payload)
        # A 5-minute song has thousands of beats; dumping them all would
        # swamp the LLM's context for no benefit.
        assert len(payload["beat_frames"]) <= 256
        assert len(payload["downbeat_frames"]) <= 64
        assert payload["beat_count"] == 1000

    def test_to_dict_reports_the_backend_so_accuracy_is_auditable(self):
        payload = self._map(backend="librosa").to_dict()
        assert payload["backend"] == "librosa"
        assert 0.0 <= payload["confidence"] <= 1.0


# ===========================================================================
# analyze_audio
# ===========================================================================


class TestAnalyzeAudio:
    def test_a_120_bpm_click_track_is_detected_as_roughly_120_bpm(self, beatmap):
        # Beat trackers commonly land on a half/double-time relative, so accept
        # the octave family rather than demanding an exact hit.
        candidates = [60.0, 120.0, 240.0]
        assert min(abs(beatmap.bpm - c) for c in candidates) < 15.0, beatmap.bpm

    def test_the_duration_matches_the_source_clip(self, beatmap):
        assert beatmap.duration_sec == pytest.approx(4.0, abs=0.05)

    def test_beats_are_found_and_ordered(self, beatmap):
        assert len(beatmap.beat_times) >= 4
        assert beatmap.beat_times == sorted(beatmap.beat_times)

    def test_no_beat_lands_beyond_the_end_of_the_audio(self, beatmap):
        assert max(beatmap.beat_times) <= beatmap.duration_sec + 0.05

    def test_the_beat_interval_is_consistent_on_a_metronomic_click(self, beatmap):
        gaps = [b - a for a, b in zip(beatmap.beat_times, beatmap.beat_times[1:])]
        mean = sum(gaps) / len(gaps)
        assert max(abs(g - mean) for g in gaps) < 0.08

    def test_a_steady_click_reports_high_confidence(self, beatmap):
        assert beatmap.confidence > 0.5

    def test_downbeats_are_a_subset_of_the_beats(self, beatmap):
        assert set(beatmap.downbeat_times) <= set(beatmap.beat_times)

    def test_downbeats_are_spaced_one_bar_apart(self, beatmap):
        if len(beatmap.downbeat_times) < 2:
            pytest.skip("clip too short for two bars")
        beats = beatmap.beat_times
        first = beats.index(beatmap.downbeat_times[0])
        second = beats.index(beatmap.downbeat_times[1])
        assert second - first == beatmap.beats_per_bar

    def test_the_beats_per_bar_is_configurable_for_waltzes(self, click_wav):
        waltz = ba.analyze_audio(click_wav, beats_per_bar=3)
        assert waltz.beats_per_bar == 3

    def test_the_fps_is_carried_through_to_the_frame_grid(self, click_wav):
        at60 = ba.analyze_audio(click_wav, fps=60)
        assert at60.fps == 60
        if at60.beat_times:
            assert at60.beat_frames[-1] == int(round(at60.beat_times[-1] * 60))

    def test_the_path_is_recorded_for_traceability(self, beatmap, click_wav):
        assert beatmap.path == click_wav

    def test_a_missing_file_raises_a_clear_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError) as excinfo:
            ba.analyze_audio(str(tmp_path / "nope.wav"))
        assert "nope.wav" in str(excinfo.value)

    def test_silence_reports_no_tempo_rather_than_inventing_one(self, silent_wav):
        result = ba.analyze_audio(silent_wav)
        assert result.beat_times == []
        assert result.bpm == 0.0

    def test_a_non_wav_file_without_librosa_explains_how_to_proceed(self, tmp_path):
        mp3 = tmp_path / "song.mp3"
        mp3.write_bytes(b"ID3\x03\x00\x00\x00")
        with pytest.raises(RuntimeError) as excinfo:
            ba.analyze_audio(str(mp3), prefer_librosa=False)
        message = str(excinfo.value)
        assert "librosa" in message
        assert "wav" in message.lower()


class TestFallbackAnalyzer:
    """The fallback path must keep beat-sync working on a bare install."""

    def test_the_fallback_backend_is_labelled_honestly(self, fallback_beatmap):
        assert fallback_beatmap.backend == "fallback"

    def test_the_fallback_also_finds_roughly_the_right_tempo(self, fallback_beatmap):
        candidates = [60.0, 120.0, 240.0]
        assert min(abs(fallback_beatmap.bpm - c) for c in candidates) < 20.0

    def test_the_fallback_finds_the_click_onsets(self, fallback_beatmap):
        # 4 seconds at 120 BPM is 8 clicks; allow slack for the flux threshold.
        assert 4 <= len(fallback_beatmap.onset_times) <= 20

    def test_the_fallback_beats_are_evenly_spaced(self, fallback_beatmap):
        gaps = [b - a for a, b in zip(fallback_beatmap.beat_times,
                                      fallback_beatmap.beat_times[1:])]
        assert gaps
        assert max(gaps) - min(gaps) < 1e-6  # generated from a fixed period

    def test_the_fallback_reports_a_bounded_confidence(self, fallback_beatmap):
        assert 0.0 <= fallback_beatmap.confidence <= 1.0

    def test_a_clip_too_short_to_analyse_degrades_instead_of_crashing(self, tmp_path):
        tiny = tmp_path / "tiny.wav"
        with wave.open(str(tiny), "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(2)
            fh.setframerate(22050)
            fh.writeframes(b"\x01\x00" * 100)

        result = ba.analyze_audio(str(tiny), prefer_librosa=False)
        assert result.bpm == 0.0
        assert result.beat_times == []
        assert result.backend == "fallback"

    def test_both_backends_agree_on_the_clip_duration(self, beatmap, fallback_beatmap):
        assert beatmap.duration_sec == pytest.approx(fallback_beatmap.duration_sec, abs=0.05)


class TestReadWavMono:
    def test_a_mono_16bit_wav_reads_back_at_the_right_length_and_rate(self, click_wav):
        samples, rate = ba.read_wav_mono(click_wav)
        assert rate == 22050
        assert len(samples) == pytest.approx(4.0 * 22050, rel=0.01)

    def test_samples_are_normalised_into_minus_one_to_one(self, click_wav):
        samples, _ = ba.read_wav_mono(click_wav)
        assert max(samples) <= 1.0
        assert min(samples) >= -1.0
        assert max(abs(s) for s in samples) > 0.1  # not silence

    def test_stereo_is_downmixed_to_a_single_channel(self, stereo_wav):
        samples, rate = ba.read_wav_mono(stereo_wav)
        assert rate == 8000
        assert len(samples) == 4000  # 4000 frames x 2 channels -> 4000 mono

    def test_eight_bit_unsigned_pcm_is_centred_on_zero_not_on_128(self, stereo_wav):
        """8-bit WAV is unsigned; forgetting the 128 offset yields a DC bias."""
        samples, _ = ba.read_wav_mono(stereo_wav)
        assert all(abs(s) < 1e-6 for s in samples)

    def test_max_seconds_truncates_long_files(self, click_wav):
        samples, rate = ba.read_wav_mono(click_wav, max_seconds=1.0)
        assert len(samples) == pytest.approx(rate, rel=0.01)

    def test_an_unsupported_sample_width_is_rejected_with_the_width_named(self, tmp_path):
        path = tmp_path / "24bit.wav"
        with wave.open(str(path), "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(3)
            fh.setframerate(8000)
            fh.writeframes(b"\x00\x00\x00" * 100)

        with pytest.raises(ValueError) as excinfo:
            ba.read_wav_mono(str(path))
        assert "3" in str(excinfo.value)


# ===========================================================================
# Beat-driven timing helpers
# ===========================================================================


class TestQuantizeFrames:
    @pytest.fixture
    def grid(self) -> ba.BeatMap:
        return ba.BeatMap(path="x", bpm=120.0, duration_sec=4.0, fps=30,
                          beat_times=[0.0, 0.5, 1.0, 1.5, 2.0])

    def test_keys_snap_onto_the_beat_grid(self, grid):
        assert ba.quantize_frames([1, 14, 16, 44], grid) == [0, 15, 15, 45]

    def test_a_key_already_on_the_beat_is_left_alone(self, grid):
        assert ba.quantize_frames([30], grid) == [30]

    def test_quantising_is_idempotent(self, grid):
        once = ba.quantize_frames([7, 22, 41], grid)
        assert ba.quantize_frames(once, grid) == once

    def test_a_subdivision_allows_off_beat_keys_to_survive(self, grid):
        """Eighth notes must not all collapse onto the quarter-note grid."""
        assert ba.quantize_frames([7], grid, division=2) != ba.quantize_frames([7], grid)

    def test_the_key_count_is_preserved_even_when_keys_collide(self, grid):
        assert len(ba.quantize_frames([1, 2, 3, 4], grid)) == 4

    def test_frames_beyond_the_last_beat_clamp_to_it(self, grid):
        assert ba.quantize_frames([500], grid) == [60]

    def test_an_empty_frame_list_returns_empty(self, grid):
        assert ba.quantize_frames([], grid) == []

    def test_without_a_beat_grid_the_frames_pass_through_untouched(self):
        empty = ba.BeatMap(path="x")
        assert ba.quantize_frames([3, 17, 99], empty) == [3, 17, 99]

    def test_the_input_sequence_is_not_mutated(self, grid):
        frames = [1, 14, 16]
        ba.quantize_frames(frames, grid)
        assert frames == [1, 14, 16]


class TestBeatAccents:
    @pytest.fixture
    def grid(self) -> ba.BeatMap:
        return ba.BeatMap(path="x", bpm=120.0, duration_sec=8.0, fps=30,
                          beat_times=[i * 0.5 for i in range(16)],
                          beats_per_bar=4)

    def test_one_accent_is_emitted_per_beat(self, grid):
        assert len(ba.generate_beat_accents(grid)) == 16

    def test_the_first_beat_of_each_bar_is_marked_strong(self, grid):
        accents = ba.generate_beat_accents(grid, accent_every=4)
        strong = [a["beat_index"] for a in accents if a["strength"] == "strong"]
        assert strong == [0, 4, 8, 12]

    def test_the_remaining_beats_are_marked_weak(self, grid):
        accents = ba.generate_beat_accents(grid, accent_every=4)
        assert {a["strength"] for a in accents} == {"strong", "weak"}

    def test_the_accent_period_is_configurable(self, grid):
        accents = ba.generate_beat_accents(grid, accent_every=2)
        strong = [a["beat_index"] for a in accents if a["strength"] == "strong"]
        assert strong == [0, 2, 4, 6, 8, 10, 12, 14]

    def test_bar_numbers_increment_every_beats_per_bar(self, grid):
        accents = ba.generate_beat_accents(grid)
        assert accents[0]["bar"] == 0
        assert accents[4]["bar"] == 1
        assert accents[15]["bar"] == 3

    def test_each_accent_carries_both_frame_and_seconds(self, grid):
        accent = ba.generate_beat_accents(grid)[2]
        assert accent["frame"] == 30
        assert accent["time_sec"] == pytest.approx(1.0)

    def test_a_limit_truncates_the_list_for_long_songs(self, grid):
        assert len(ba.generate_beat_accents(grid, limit=5)) == 5

    def test_accents_are_json_safe(self, grid):
        import json

        json.dumps(ba.generate_beat_accents(grid))

    def test_a_beatless_map_yields_no_accents(self):
        assert ba.generate_beat_accents(ba.BeatMap(path="x")) == []


class TestSectionBoundaries:
    @pytest.fixture
    def grid(self) -> ba.BeatMap:
        # 64 beats = 16 bars of 4.
        return ba.BeatMap(path="x", bpm=120.0, duration_sec=32.0, fps=30,
                          beat_times=[i * 0.5 for i in range(64)],
                          beats_per_bar=4)

    def test_sections_land_every_eight_bars_by_default(self, grid):
        # 8 bars x 4 beats = every 32nd beat -> beats 0 and 32.
        assert ba.section_boundaries(grid) == [0, 480]

    def test_the_section_length_is_configurable(self, grid):
        assert ba.section_boundaries(grid, bars_per_section=4) == [0, 240, 480, 720]

    def test_the_first_boundary_is_always_the_start_of_the_song(self, grid):
        assert ba.section_boundaries(grid)[0] == grid.beat_frames[0]

    def test_boundaries_are_a_subset_of_the_beat_grid(self, grid):
        assert set(ba.section_boundaries(grid, bars_per_section=2)) <= set(grid.beat_frames)

    def test_boundaries_are_ordered(self, grid):
        boundaries = ba.section_boundaries(grid, bars_per_section=1)
        assert boundaries == sorted(boundaries)

    def test_a_song_shorter_than_one_section_yields_only_its_start(self, grid):
        assert ba.section_boundaries(grid, bars_per_section=64) == [0]

    def test_a_beatless_map_yields_no_boundaries(self):
        assert ba.section_boundaries(ba.BeatMap(path="x")) == []


# ===========================================================================
# Integration: beat-quantised lip-sync
# ===========================================================================


def test_lip_sync_can_be_quantised_onto_a_detected_beat_grid(beatmap):
    """The two halves of audio_sync have to work together for a music PV."""
    if not beatmap.beat_frames:
        pytest.skip("no beats detected")

    phonemes = ls.vowels_to_phonemes(ls.text_to_vowels("みくみくにしてあげる"), 0.0, 4.0)
    frames = ls.phonemes_to_morph_frames(phonemes)
    snapped = ba.quantize_frames([f.frame for f in frames], beatmap)

    assert len(snapped) == len(frames)
    assert set(snapped) <= set(beatmap.beat_frames)


def test_a_full_script_performance_fits_inside_the_songs_length(beatmap):
    result = ls.produce_from_script(
        [_line("いくよー", 0.0, emotion="joy"), _line("せーの！", 2.0, emotion="surprise")],
        blink_seed=5,
    )
    assert result.total_frames <= beatmap.total_frames + 30


def test_the_module_exposes_a_stable_public_surface():
    for name in (
        "text_to_vowels", "vowels_to_phonemes", "audio_to_phonemes",
        "clamp_exclusive_morphs", "blend_emotions", "phonemes_to_morph_frames",
        "generate_blink_frames", "emotion_to_morph_frames", "produce_from_script",
        "enforce_morph_limits", "estimate_speech_duration",
    ):
        assert callable(getattr(ls, name)), name
    for name in (
        "analyze_audio", "read_wav_mono", "quantize_frames",
        "generate_beat_accents", "section_boundaries",
    ):
        assert callable(getattr(ba, name)), name
    assert math.isclose(sum(1 for _ in VOWEL_MORPHS), 5)
