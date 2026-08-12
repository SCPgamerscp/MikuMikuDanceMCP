"""Tests for :mod:`mmd_mcp.core.lighting`.

Three separable concerns live in this module and the tests keep them separate:

* **Light keys** are native VMD data -- we own them completely, so they get
  exact numeric assertions.
* **MME effect plans** are *declarative proposals*.  MMD stores effect state in
  .emm files we refuse to write blind, so the deliverable is a plan a human
  approves.  The tests assert the plan never claims to have been applied.
* **Environment (wind/gravity)** is half native (gravity) and half advisory
  (wind), and the payload has to say which is which.
"""

from __future__ import annotations

import json
import math

import pytest

from mmd_mcp.core import lighting

# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(lighting.LIGHT_PRESETS))
def test_every_light_preset_is_in_range_and_points_somewhere(name):
    color, direction = lighting.LIGHT_PRESETS[name]
    assert len(color) == 3 and len(direction) == 3
    assert all(0.0 <= c <= 1.0 for c in color), "MMD light colour is 0..1, not 0..255"
    assert any(abs(d) > 1e-6 for d in direction), "a zero direction vector lights nothing"


def test_the_default_preset_matches_mmds_own_default_grey():
    """MMD boots with 154/255 grey; 'default' must mean *unchanged*."""
    color, direction = lighting.LIGHT_PRESETS["default"]
    # 154/255 == 0.60392; the table rounds to 0.602, which is the same byte
    # once MMD quantises it back. Tolerance is one 8-bit step.
    assert color == pytest.approx((154 / 255,) * 3, abs=1 / 255)
    assert direction[1] < 0, "the default light comes from above"


def test_warm_and_cool_presets_actually_differ_in_hue():
    warm, _ = lighting.LIGHT_PRESETS["stage_warm"]
    cool, _ = lighting.LIGHT_PRESETS["stage_cool"]
    assert warm[0] > warm[2], "warm light is red-dominant"
    assert cool[2] > cool[0], "cool light is blue-dominant"


def test_sunset_is_dimmer_and_redder_than_noon():
    noon, _ = lighting.LIGHT_PRESETS["noon"]
    sunset, _ = lighting.LIGHT_PRESETS["sunset"]
    assert sum(sunset) < sum(noon)
    assert sunset[0] / max(sunset[2], 1e-6) > noon[0] / max(noon[2], 1e-6)


def test_horror_lighting_comes_from_below():
    """Uplighting is the whole trick; a +Y travel direction means from underneath."""
    _, direction = lighting.LIGHT_PRESETS["horror"]
    assert direction[1] > 0


def test_backlight_travels_towards_the_camera():
    _, direction = lighting.LIGHT_PRESETS["backlight"]
    assert direction[2] > 0, "a rim/back light must come from behind the subject"


def test_blackout_is_almost_but_not_exactly_black():
    """Pure zero kills MME effects that divide by luminance; keep a floor."""
    color, _ = lighting.LIGHT_PRESETS["blackout"]
    assert 0.0 < max(color) < 0.05


def test_preset_lookup_tolerates_spacing_case_and_hyphens():
    assert lighting.light_preset(" Golden-Hour ") == lighting.LIGHT_PRESETS["golden_hour"]


def test_unknown_preset_lists_the_alternatives():
    with pytest.raises(KeyError) as excinfo:
        lighting.light_preset("disco_inferno")
    assert "stage_pink" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Single keys
# ---------------------------------------------------------------------------


def test_make_light_frame_uses_the_named_preset():
    frame = lighting.make_light_frame(30, "sunset")
    assert frame.frame == 30
    assert frame.color == pytest.approx(lighting.LIGHT_PRESETS["sunset"][0])


def test_intensity_dims_without_shifting_the_hue():
    """'Make it darker' must not turn a sunset grey."""
    full = lighting.make_light_frame(0, "stage_pink", intensity=1.0)
    half = lighting.make_light_frame(0, "stage_pink", intensity=0.5)
    for a, b in zip(full.color, half.color):
        assert b == pytest.approx(a * 0.5)


def test_intensity_above_one_is_clamped_not_wrapped():
    """An 8-bit wrap would turn an over-bright white into black in the render."""
    frame = lighting.make_light_frame(0, "stage_white", intensity=10.0)
    assert all(c == pytest.approx(1.0) for c in frame.color)


def test_explicit_colour_and_direction_override_the_preset():
    frame = lighting.make_light_frame(
        5, "night", color=(1.0, 0.0, 0.0), direction=(0.0, -1.0, 0.0)
    )
    assert frame.color == pytest.approx((1.0, 0.0, 0.0))
    assert frame.direction == pytest.approx((0.0, -1.0, 0.0))


def test_light_key_clamps_out_of_range_colour_on_conversion():
    key = lighting.LightKey(frame=0, color=(2.0, -1.0, 0.5))
    assert key.to_light_frame().color == pytest.approx((1.0, 0.0, 0.5))


def test_light_key_serializes_for_the_mcp_wire():
    payload = lighting.LightKey(frame=12, label="sunset start").to_dict()
    json.dumps(payload)
    assert payload["frame"] == 12 and payload["label"] == "sunset start"


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(lighting.GRADIENT_PRESETS))
def test_every_gradient_preset_builds(name):
    frames = lighting.build_light_gradient(0, 300, preset=name)
    assert frames
    assert frames[0].frame == 0 and frames[-1].frame == 300


def test_gradient_stops_are_ordered_and_span_zero_to_one():
    for name, stops in lighting.GRADIENT_PRESETS.items():
        positions = [p for p, _ in stops]
        assert positions == sorted(positions), f"{name} stops are out of order"
        assert positions[0] == pytest.approx(0.0) and positions[-1] == pytest.approx(1.0)


def test_a_sunset_gradient_gets_progressively_darker():
    """The point of the preset -- if brightness does not fall, it is not a sunset."""
    frames = lighting.build_light_gradient(0, 600, preset="sunset", steps=10, easing="linear")
    brightness = [sum(f.color) for f in frames]
    assert brightness[0] > brightness[-1]
    assert brightness[-1] < brightness[len(brightness) // 2]


def test_a_sunrise_gradient_is_the_mirror_image():
    frames = lighting.build_light_gradient(0, 600, preset="sunrise", steps=10, easing="linear")
    brightness = [sum(f.color) for f in frames]
    assert brightness[-1] > brightness[0]


def test_gradient_endpoints_match_their_stop_presets_exactly():
    """Ending 'nearly' at night leaves a visible pop when the next shot starts."""
    frames = lighting.build_light_gradient(0, 240, preset="fade_out", steps=6, easing="linear")
    assert frames[0].color == pytest.approx(lighting.LIGHT_PRESETS["default"][0])
    assert frames[-1].color == pytest.approx(lighting.LIGHT_PRESETS["blackout"][0])


def test_more_steps_give_a_smoother_ramp():
    coarse = lighting.build_light_gradient(0, 600, preset="sunset", steps=3)
    fine = lighting.build_light_gradient(0, 600, preset="sunset", steps=24)
    assert len(fine) > len(coarse)


def test_gradient_keys_are_unique_and_sorted():
    """Two keys on one frame is a corrupt VMD; MMD keeps whichever it read last."""
    frames = lighting.build_light_gradient(0, 8, preset="sunset", steps=24)
    numbers = [f.frame for f in frames]
    assert numbers == sorted(numbers)
    assert len(numbers) == len(set(numbers))


def test_custom_stops_bypass_the_preset_table():
    frames = lighting.build_light_gradient(
        0, 120, stops=[(0.0, "stage_green"), (1.0, "stage_pink")], steps=5, easing="linear"
    )
    assert frames[0].color == pytest.approx(lighting.LIGHT_PRESETS["stage_green"][0])
    assert frames[-1].color == pytest.approx(lighting.LIGHT_PRESETS["stage_pink"][0])


def test_unsorted_custom_stops_are_sorted_rather_than_rejected():
    frames = lighting.build_light_gradient(
        0, 120, stops=[(1.0, "night"), (0.0, "noon")], steps=4, easing="linear"
    )
    assert sum(frames[0].color) > sum(frames[-1].color)


def test_gradient_intensity_scales_the_whole_ramp():
    full = lighting.build_light_gradient(0, 120, preset="sunset", steps=5, intensity=1.0)
    dim = lighting.build_light_gradient(0, 120, preset="sunset", steps=5, intensity=0.4)
    assert sum(sum(f.color) for f in dim) < sum(sum(f.color) for f in full)


def test_gradient_directions_are_normalised():
    """MMD accepts any length, but a normalised vector keeps shadow angles sane."""
    for f in lighting.build_light_gradient(0, 300, preset="sunset", steps=8):
        assert math.sqrt(sum(c * c for c in f.direction)) == pytest.approx(1.0, abs=1e-5)


def test_an_inverted_frame_range_is_rejected_loudly():
    with pytest.raises(ValueError):
        lighting.build_light_gradient(300, 100, preset="sunset")


def test_unknown_gradient_lists_the_alternatives():
    with pytest.raises(KeyError) as excinfo:
        lighting.build_light_gradient(0, 100, preset="vaporwave")
    assert "sunrise" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Flicker and live lighting
# ---------------------------------------------------------------------------


def test_flicker_varies_the_brightness_around_the_preset():
    frames = lighting.build_light_flicker(0, 120, preset="indoor_warm", seed=1)
    brightness = {round(sum(f.color), 6) for f in frames}
    assert len(brightness) > 1, "a flicker that never changes is just a light"


def test_flicker_is_reproducible_for_a_given_seed():
    """A re-render of half a shot must match the first take."""
    a = lighting.build_light_flicker(0, 120, seed=7)
    b = lighting.build_light_flicker(0, 120, seed=7)
    c = lighting.build_light_flicker(0, 120, seed=8)
    assert [f.color for f in a] == [f.color for f in b]
    assert [f.color for f in a] != [f.color for f in c]


def test_flicker_amplitude_bounds_the_deviation():
    base = sum(lighting.LIGHT_PRESETS["indoor_warm"][0])
    for f in lighting.build_light_flicker(0, 300, amplitude=0.1, seed=3):
        assert abs(sum(f.color) - base) <= base * 0.1 + 1e-6


def test_flicker_period_controls_the_key_density():
    slow = lighting.build_light_flicker(0, 300, period_frames=30, seed=0)
    fast = lighting.build_light_flicker(0, 300, period_frames=3, seed=0)
    assert len(fast) > len(slow)


def test_live_lighting_changes_colour_on_the_supplied_beats():
    """Spec 4.4: stage lighting must land on the music, not on a metronome."""
    beats = list(range(0, 480, 30))
    frames = lighting.build_live_lighting(480, beat_frames=beats, change_every=4)
    change_frames = {f.frame for f in frames}
    assert {0, 120, 240, 360} <= change_frames


def test_live_lighting_cycles_through_the_palette():
    frames = lighting.build_live_lighting(
        400, palette=("stage_pink", "stage_green"), change_every=1,
        beat_frames=[0, 50, 100, 150],
    )
    # Each change emits a punch key then a settle key; the settle keys hold the
    # true palette colour.
    colors = {tuple(round(c, 4) for c in f.color) for f in frames}
    pink = tuple(round(c, 4) for c in lighting.LIGHT_PRESETS["stage_pink"][0])
    green = tuple(round(c, 4) for c in lighting.LIGHT_PRESETS["stage_green"][0])
    assert pink in colors and green in colors


def test_live_lighting_punches_brighter_on_the_beat_then_settles():
    frames = lighting.build_live_lighting(
        200, beat_frames=[0, 100], change_every=1, punch=1.4, punch_frames=2
    )
    by_frame = {f.frame: f for f in frames}
    assert sum(by_frame[0].color) > sum(by_frame[2].color), "the strobe must decay"


def test_live_lighting_without_beats_still_produces_a_usable_track():
    frames = lighting.build_live_lighting(600)
    assert len(frames) >= 4
    assert [f.frame for f in frames] == sorted(f.frame for f in frames)


def test_an_empty_palette_is_rejected():
    with pytest.raises(ValueError):
        lighting.build_live_lighting(300, palette=())


# ---------------------------------------------------------------------------
# Assembly into a VMD
# ---------------------------------------------------------------------------


def test_lighting_to_motion_produces_a_camera_light_vmd():
    frames = lighting.build_light_gradient(0, 300, preset="sunset", steps=6)
    motion = lighting.lighting_to_motion(frames)
    assert motion.model_name == "カメラ・照明"
    assert len(motion.light_frames) == len(frames)
    assert not motion.bone_frames and not motion.morph_frames


def test_lighting_to_motion_attaches_self_shadow_keys():
    shadow = lighting.build_self_shadow_track(0, 300, mode=2)
    motion = lighting.lighting_to_motion(
        lighting.build_light_gradient(0, 300, steps=4), self_shadow_frames=shadow
    )
    assert [s.mode for s in motion.self_shadow_frames] == [2, 2]
    assert [s.frame for s in motion.self_shadow_frames] == [0, 300]


def test_merging_lighting_replaces_same_frame_keys_instead_of_duplicating():
    motion = lighting.lighting_to_motion([lighting.make_light_frame(0, "night")])
    lighting.merge_lighting_into(motion, [lighting.make_light_frame(0, "noon")])
    assert len(motion.light_frames) == 1
    assert motion.light_frames[0].color == pytest.approx(lighting.LIGHT_PRESETS["noon"][0])


def test_merging_keeps_the_result_sorted():
    motion = lighting.lighting_to_motion([lighting.make_light_frame(100, "night")])
    lighting.merge_lighting_into(
        motion, [lighting.make_light_frame(50, "noon"), lighting.make_light_frame(10, "dusk")]
    )
    assert [f.frame for f in motion.light_frames] == [10, 50, 100]


# ---------------------------------------------------------------------------
# MME effect plans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(lighting.MME_PRESETS))
def test_every_mme_preset_is_documented(name):
    spec = lighting.MME_PRESETS[name]
    assert spec["effect"] and spec["purpose"], "an undocumented effect is unusable by an LLM"


def test_an_effect_plan_never_claims_to_have_been_applied():
    """Spec 5: MME state lives in .emm; we propose, the user applies."""
    payload = lighting.build_effect_plan(["autoluminous"]).to_dict()
    assert payload["applied"] is False
    assert payload["requires_user_approval"] is True


def test_an_effect_plan_carries_the_files_to_load():
    plan = lighting.build_effect_plan(["autoluminous"])
    assert plan.effects == ["AutoLuminous"]
    assert any("AutoLuminous" in f for f in plan.load_files)
    assert plan.settings, "the preset's default parameters should be spelled out"


def test_effect_parameters_can_be_overridden_per_preset():
    plan = lighting.build_effect_plan(
        ["autoluminous"], overrides={"autoluminous": {"LightPower": 3.5}}
    )
    power = next(s for s in plan.settings if s.parameter == "LightPower")
    assert power.value == 3.5


def test_stacking_raymmd_with_a_second_bloom_effect_warns():
    """The single most common 'why is everything white' beginner mistake."""
    plan = lighting.build_effect_plan(["raymmd", "autoluminous"])
    assert any("Ray-MMD" in w for w in plan.warnings)


def test_raymmd_alone_does_not_warn():
    assert lighting.build_effect_plan(["raymmd"]).warnings == []


def test_shadow_works_warns_about_doubled_shadows():
    plan = lighting.build_effect_plan(["shadow_works"])
    assert any("self-shadow" in w for w in plan.warnings)


def test_an_unknown_effect_is_reported_but_does_not_abort_the_plan():
    """One typo must not throw away the four effects that were spelled right."""
    plan = lighting.build_effect_plan(["autoluminous", "raytracing_9000"])
    assert plan.effects == ["AutoLuminous"]
    assert any("raytracing_9000" in w for w in plan.warnings)


def test_an_effect_plan_can_target_a_specific_model():
    plan = lighting.build_effect_plan(["autoluminous"], target="model:Miku")
    assert all(s.target == "model:Miku" for s in plan.settings)


def test_an_empty_plan_knows_it_is_empty():
    assert lighting.build_effect_plan([]).is_empty


def test_the_plan_summary_is_readable_by_a_human_reviewer():
    text = lighting.build_effect_plan(["raymmd", "autoluminous"]).human_summary()
    assert "load AutoLuminous" in text
    assert "!" in text, "warnings must be visible in the summary the user approves"


# ---------------------------------------------------------------------------
# Wind and gravity
# ---------------------------------------------------------------------------


def test_wind_gusts_instead_of_blowing_flat():
    keys = lighting.build_wind_track(0, 240, base_speed=1.0, gust_speed=3.0, steps=24)
    speeds = [k.speed for k in keys]
    assert max(speeds) > min(speeds) + 0.5, "constant wind reads as a desk fan"
    assert min(speeds) >= 1.0 - 1e-6 and max(speeds) <= 3.0 + 1e-6


def test_wind_direction_is_normalised():
    keys = lighting.build_wind_track(0, 120, direction=(10.0, 0.0, 0.0))
    assert keys[0].direction == pytest.approx((1.0, 0.0, 0.0))


def test_wind_turbulence_tracks_the_gust():
    keys = lighting.build_wind_track(0, 240, turbulence=0.5, steps=24)
    strongest = max(keys, key=lambda k: k.speed)
    weakest = min(keys, key=lambda k: k.speed)
    assert strongest.turbulence > weakest.turbulence


def test_an_inverted_wind_range_is_rejected():
    with pytest.raises(ValueError):
        lighting.build_wind_track(200, 100)


@pytest.mark.parametrize("name", sorted(lighting.GRAVITY_PRESETS))
def test_every_gravity_preset_is_physically_stated(name):
    accel, direction, noise = lighting.GRAVITY_PRESETS[name]
    assert accel >= 0.0 and noise >= 0
    assert any(abs(d) > 1e-6 for d in direction)


def test_moon_gravity_is_weaker_than_earth_and_zero_g_is_zero():
    assert lighting.GRAVITY_PRESETS["moon"][0] < lighting.GRAVITY_PRESETS["earth"][0]
    assert lighting.GRAVITY_PRESETS["zero_g"][0] == 0.0


def test_gravity_can_switch_partway_through_the_timeline():
    """Spec 4.4: a keyframed gravity controller, not one global setting."""
    keys = lighting.build_gravity_track([(0, "earth"), (300, "moon"), (600, "zero_g")])
    assert [k.frame for k in keys] == [0, 300, 600]
    assert [round(k.acceleration, 2) for k in keys] == [9.8, 1.62, 0.0]


def test_gravity_keyframes_are_sorted_even_if_given_out_of_order():
    keys = lighting.build_gravity_track([(300, "moon"), (0, "earth")])
    assert [k.frame for k in keys] == [0, 300]


def test_a_constant_gravity_preset_brackets_the_range():
    keys = lighting.build_gravity_track(start_frame=0, preset="heavy", end_frame=500)
    assert [k.frame for k in keys] == [0, 500]
    assert keys[0].acceleration == lighting.GRAVITY_PRESETS["heavy"][0]


def test_unknown_gravity_preset_lists_the_alternatives():
    with pytest.raises(KeyError) as excinfo:
        lighting.build_gravity_track(preset="jupiter")
    assert "underwater" in str(excinfo.value)


@pytest.mark.parametrize(
    "scenario", ["indoor", "still", "outdoor_breeze", "storm", "underwater", "space"]
)
def test_every_environment_scenario_builds(scenario):
    plan = lighting.build_environment_plan(0, 600, scenario=scenario)
    assert plan.gravity, "every scenario must pin gravity explicitly"
    assert plan.notes, "the user needs to know what was assumed"
    json.dumps(plan.to_dict())


def test_indoor_has_no_wind_and_a_storm_has_a_lot():
    indoor = lighting.build_environment_plan(0, 600, scenario="indoor")
    storm = lighting.build_environment_plan(0, 600, scenario="storm")
    assert indoor.wind == []
    assert max(k.speed for k in storm.wind) > 5.0


def test_underwater_uses_reduced_gravity_and_upward_drift():
    plan = lighting.build_environment_plan(0, 600, scenario="underwater")
    assert plan.gravity[0].acceleration == lighting.GRAVITY_PRESETS["underwater"][0]
    assert plan.wind[0].direction[1] > 0, "particles drift upward under water"


def test_space_turns_gravity_off_and_warns_cloth_will_never_settle():
    plan = lighting.build_environment_plan(0, 600, scenario="space")
    assert plan.gravity[0].acceleration == 0.0
    assert any("float" in n or "settle" in n for n in plan.notes)


def test_an_environment_plan_is_also_only_a_proposal():
    payload = lighting.build_environment_plan(0, 300, scenario="storm").to_dict()
    assert payload["applied"] is False and payload["requires_user_approval"] is True


def test_unknown_scenario_lists_the_alternatives():
    with pytest.raises(KeyError) as excinfo:
        lighting.build_environment_plan(0, 100, scenario="volcano")
    assert "outdoor_breeze" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Self-documentation
# ---------------------------------------------------------------------------


def test_describe_lighting_lists_everything_the_llm_can_ask_for():
    doc = lighting.describe_lighting()
    json.dumps(doc)
    assert set(doc["light_presets"]) == set(lighting.LIGHT_PRESETS)
    assert set(doc["gradient_presets"]) == set(lighting.GRADIENT_PRESETS)
    assert set(doc["mme_presets"]) == set(lighting.MME_PRESETS)
    assert set(doc["gravity_presets"]) == set(lighting.GRAVITY_PRESETS)


def test_describe_lighting_explains_the_linear_interpolation_gotcha():
    """It is the reason gradients need many keys; the LLM must be told once."""
    notes = " ".join(lighting.describe_lighting()["notes"]).lower()
    assert "linear" in notes
    assert "mme" in notes


def test_documented_scenarios_are_the_ones_that_actually_build():
    for scenario in lighting.describe_lighting()["environment_scenarios"]:
        lighting.build_environment_plan(0, 120, scenario=scenario)
