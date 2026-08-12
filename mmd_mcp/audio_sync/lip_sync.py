"""Lip-sync, blinking and emotion morph generation.

Two input routes:

* **text** -- Japanese (kana/romaji) or English is converted to a vowel
  sequence and distributed over a time span. No audio required, which is what
  makes "generate the whole PV from a script" possible.
* **audio** -- formant/energy analysis of a WAV picks the vowel per frame,
  giving mouth shapes that actually track the recording.

Morph weights always pass through :func:`clamp_exclusive_morphs` so the five
vowel morphs can never sum above 1.0 -- that overshoot is exactly what tears
a model's face mesh apart.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from ..core.bone_names import (
    EMOTION_MORPHS,
    EXCLUSIVE_MORPH_GROUPS,
    VOWEL_MORPHS,
    normalize_morph_name,
)
from ..parsers.vmd_parser import MorphFrame, VmdMotion

# ---------------------------------------------------------------------------
# Text -> vowels
# ---------------------------------------------------------------------------

#: Kana -> vowel. Covers hiragana + katakana; the vowel is what drives the mouth.
_KANA_VOWELS: dict[str, str] = {}


def _build_kana_table() -> None:
    rows = [
        ("あいうえお", "aiueo"), ("かきくけこ", "aiueo"), ("さしすせそ", "aiueo"),
        ("たちつてと", "aiueo"), ("なにぬねの", "aiueo"), ("はひふへほ", "aiueo"),
        ("まみむめも", "aiueo"), ("やゆよ", "auo"), ("らりるれろ", "aiueo"),
        ("わをん", "aon"), ("がぎぐげご", "aiueo"), ("ざじずぜぞ", "aiueo"),
        ("だぢづでど", "aiueo"), ("ばびぶべぼ", "aiueo"), ("ぱぴぷぺぽ", "aiueo"),
        ("ぁぃぅぇぉ", "aiueo"), ("ゃゅょ", "auo"),
        ("アイウエオ", "aiueo"), ("カキクケコ", "aiueo"), ("サシスセソ", "aiueo"),
        ("タチツテト", "aiueo"), ("ナニヌネノ", "aiueo"), ("ハヒフヘホ", "aiueo"),
        ("マミムメモ", "aiueo"), ("ヤユヨ", "auo"), ("ラリルレロ", "aiueo"),
        ("ワヲン", "aon"), ("ガギグゲゴ", "aiueo"), ("ザジズゼゾ", "aiueo"),
        ("ダヂヅデド", "aiueo"), ("バビブベボ", "aiueo"), ("パピプペポ", "aiueo"),
        ("ァィゥェォ", "aiueo"), ("ャュョ", "auo"),
    ]
    for kana, vowels in rows:
        for k, v in zip(kana, vowels):
            _KANA_VOWELS[k] = v


_build_kana_table()

#: English/romaji vowel letters.
_LATIN_VOWELS = {"a": "a", "e": "e", "i": "i", "o": "o", "u": "u", "y": "i"}


@dataclass(slots=True)
class Phoneme:
    """One mouth shape with its timing, in seconds."""

    vowel: str            # a|i|u|e|o|n (n == closed)
    start: float
    end: float
    intensity: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "vowel": self.vowel,
            "start": round(self.start, 4),
            "end": round(self.end, 4),
            "intensity": round(self.intensity, 3),
        }


def text_to_vowels(text: str) -> list[str]:
    """Extract the vowel sequence that drives the mouth from arbitrary text."""
    vowels: list[str] = []
    for char in text:
        if char in _KANA_VOWELS:
            vowels.append(_KANA_VOWELS[char])
        elif char == "ー" and vowels:
            vowels.append(vowels[-1])          # long vowel: hold the previous shape
        elif char == "っ" or char == "ッ":
            vowels.append("n")                  # geminate: brief closure
        elif char.lower() in _LATIN_VOWELS:
            vowels.append(_LATIN_VOWELS[char.lower()])
        elif char in ".,!?、。！？\n":
            vowels.append("n")                  # punctuation: close the mouth
    return vowels


def vowels_to_phonemes(
    vowels: Sequence[str],
    start_sec: float,
    end_sec: float,
    *,
    min_duration: float = 0.055,
) -> list[Phoneme]:
    """Distribute vowels evenly across a time span."""
    if not vowels:
        return []
    total = max(0.01, end_sec - start_sec)
    step = max(min_duration, total / len(vowels))

    phonemes: list[Phoneme] = []
    t = start_sec
    for v in vowels:
        # Closed mouth ('n') gets a shorter slot; open vowels breathe.
        duration = step * (0.6 if v == "n" else 1.0)
        phonemes.append(
            Phoneme(vowel=v, start=t, end=min(end_sec, t + duration),
                    intensity=0.0 if v == "n" else 1.0)
        )
        t += duration
        if t >= end_sec:
            break
    return phonemes


# ---------------------------------------------------------------------------
# Audio -> vowels
# ---------------------------------------------------------------------------

#: Rough first/second formant centres (Hz) for Japanese vowels.
FORMANTS: dict[str, tuple[float, float]] = {
    "a": (800.0, 1200.0),
    "i": (300.0, 2300.0),
    "u": (350.0, 1200.0),
    "e": (500.0, 1900.0),
    "o": (500.0, 900.0),
}


def audio_to_phonemes(
    audio_path: str,
    *,
    hop_sec: float = 0.04,
    silence_threshold: float = 0.02,
) -> list[Phoneme]:
    """Estimate the vowel track from a WAV by matching spectral peaks to formants."""
    import numpy as np

    from .bpm_analyzer import read_wav_mono

    samples, sr = read_wav_mono(audio_path)
    if not samples:
        return []

    hop = max(1, int(sr * hop_sec))
    window = np.hanning(hop)
    freqs = np.fft.rfftfreq(hop, 1.0 / sr)

    phonemes: list[Phoneme] = []
    for i in range(0, len(samples) - hop, hop):
        chunk = np.asarray(samples[i : i + hop], dtype=np.float64)
        rms = float(np.sqrt(np.mean(chunk**2)))
        t0 = i / sr
        t1 = (i + hop) / sr

        if rms < silence_threshold:
            phonemes.append(Phoneme("n", t0, t1, 0.0))
            continue

        spectrum = np.abs(np.fft.rfft(chunk * window))
        # F1 in 200-1000 Hz, F2 in 800-3000 Hz.
        f1 = _peak_in_band(spectrum, freqs, 200.0, 1000.0)
        f2 = _peak_in_band(spectrum, freqs, 800.0, 3000.0)

        best, best_dist = "a", float("inf")
        for vowel, (cf1, cf2) in FORMANTS.items():
            dist = ((f1 - cf1) / cf1) ** 2 + ((f2 - cf2) / cf2) ** 2
            if dist < best_dist:
                best, best_dist = vowel, dist

        intensity = min(1.0, rms / max(silence_threshold * 6.0, 1e-6))
        phonemes.append(Phoneme(best, t0, t1, intensity))

    return _merge_runs(phonemes)


def _peak_in_band(spectrum, freqs, low: float, high: float) -> float:
    import numpy as np

    mask = (freqs >= low) & (freqs <= high)
    if not mask.any():
        return (low + high) * 0.5
    band = spectrum[mask]
    return float(freqs[mask][int(np.argmax(band))])


def _merge_runs(phonemes: Sequence[Phoneme], min_duration: float = 0.05) -> list[Phoneme]:
    """Collapse consecutive identical vowels into single, longer phonemes."""
    if not phonemes:
        return []
    merged = [Phoneme(phonemes[0].vowel, phonemes[0].start, phonemes[0].end,
                      phonemes[0].intensity)]
    for p in phonemes[1:]:
        last = merged[-1]
        if p.vowel == last.vowel:
            last.end = p.end
            last.intensity = max(last.intensity, p.intensity)
        else:
            merged.append(Phoneme(p.vowel, p.start, p.end, p.intensity))
    return [p for p in merged if p.duration >= min_duration or p.vowel == "n"]


# ---------------------------------------------------------------------------
# Morph exclusivity
# ---------------------------------------------------------------------------

def clamp_exclusive_morphs(
    weights: dict[str, float],
    *,
    max_total: float = 1.0,
) -> dict[str, float]:
    """Normalise each exclusive morph group so its members never exceed 1.0.

    Without this, "smile 0.8 + surprise 0.7" pushes the mouth morph sum to 1.5
    and the face mesh visibly tears. Groups are scaled proportionally, which
    preserves the *ratio* the director asked for.
    """
    out = {k: max(0.0, min(1.0, v)) for k, v in weights.items()}

    for members in EXCLUSIVE_MORPH_GROUPS.values():
        present = [m for m in members if m in out and out[m] > 0.0]
        if len(present) < 1:
            continue
        total = sum(out[m] for m in present)
        if total > max_total:
            scale = max_total / total
            for m in present:
                out[m] = round(out[m] * scale, 5)
    return out


def blend_emotions(mix: dict[str, float]) -> dict[str, float]:
    """Combine named emotions by ratio, e.g. ``{"joy": 0.8, "surprise": 0.2}``.

    Ratios are normalised first, so "80% + 20%" and "8 + 2" behave identically.
    """
    total = sum(max(0.0, v) for v in mix.values())
    if total <= 0:
        return {}

    weights: dict[str, float] = {}
    for emotion, ratio in mix.items():
        key = emotion.strip().lower()
        recipe = EMOTION_MORPHS.get(key)
        if recipe is None:
            raise KeyError(
                f"Unknown emotion '{emotion}'. Available: {sorted(EMOTION_MORPHS)}"
            )
        share = max(0.0, ratio) / total
        for morph, weight in recipe.items():
            weights[morph] = weights.get(morph, 0.0) + weight * share

    return clamp_exclusive_morphs(weights)


# ---------------------------------------------------------------------------
# VMD generation
# ---------------------------------------------------------------------------

def phonemes_to_morph_frames(
    phonemes: Sequence[Phoneme],
    *,
    fps: int = 30,
    frame_offset: int = 0,
    attack_frames: int = 1,
    max_open: float = 0.9,
) -> list[MorphFrame]:
    """Convert a phoneme track into MMD mouth morph keyframes.

    Each phoneme gets an open key and a close key, and every *other* vowel
    morph is explicitly zeroed at the same instant. Zeroing matters: without
    it, the previous vowel lingers and the mouth turns to mush.
    """
    frames: list[MorphFrame] = []
    all_morphs = list(VOWEL_MORPHS.values())

    for p in phonemes:
        start = frame_offset + int(round(p.start * fps))
        end = frame_offset + int(round(p.end * fps))
        if end <= start:
            end = start + 1

        target = VOWEL_MORPHS.get(p.vowel)
        peak = min(max_open, max_open * p.intensity)
        hold = max(start + attack_frames, end - attack_frames)

        for morph in all_morphs:
            weight = peak if morph == target else 0.0
            frames.append(MorphFrame(name=morph, frame=start, weight=0.0 if morph != target else weight * 0.35))
            frames.append(MorphFrame(name=morph, frame=hold, weight=weight))
        # Close at the end of the phoneme.
        if target is not None:
            frames.append(MorphFrame(name=target, frame=end, weight=weight * 0.2 if p.vowel != "n" else 0.0))

    return frames


def generate_blink_frames(
    duration_frames: int,
    *,
    fps: int = 30,
    start_frame: int = 0,
    interval_sec: float = 4.0,
    jitter_sec: float = 1.6,
    blink_frames: int = 4,
    morph: str = "まばたき",
    seed: int | None = None,
    double_blink_chance: float = 0.18,
) -> list[MorphFrame]:
    """Randomised, human-looking blinking.

    Real blinks are neither perfectly periodic nor uniformly random: they
    cluster. We model that with a jittered interval plus an occasional double
    blink.
    """
    rng = random.Random(seed)
    frames: list[MorphFrame] = []
    frame = start_frame + int(rng.uniform(0.5, interval_sec) * fps)
    end = start_frame + duration_frames

    while frame < end:
        for offset in (0, int(blink_frames * 2.2)) if rng.random() < double_blink_chance else (0,):
            f0 = frame + offset
            if f0 >= end:
                break
            frames.append(MorphFrame(name=morph, frame=max(0, f0 - 1), weight=0.0))
            frames.append(MorphFrame(name=morph, frame=f0 + blink_frames // 2, weight=1.0))
            frames.append(MorphFrame(name=morph, frame=f0 + blink_frames, weight=0.0))
        gap = interval_sec + rng.uniform(-jitter_sec, jitter_sec)
        frame += max(int(fps * 0.8), int(gap * fps))

    return frames


def emotion_to_morph_frames(
    emotion_mix: dict[str, float],
    start_frame: int,
    end_frame: int,
    *,
    fade_frames: int = 6,
) -> list[MorphFrame]:
    """Key an emotion in and out over a span."""
    weights = blend_emotions(emotion_mix)
    frames: list[MorphFrame] = []
    for morph, weight in weights.items():
        frames.append(MorphFrame(name=morph, frame=max(0, start_frame - fade_frames), weight=0.0))
        frames.append(MorphFrame(name=morph, frame=start_frame, weight=weight))
        frames.append(MorphFrame(name=morph, frame=max(start_frame, end_frame - fade_frames),
                                 weight=weight))
        frames.append(MorphFrame(name=morph, frame=end_frame, weight=0.0))
    return frames


# ---------------------------------------------------------------------------
# Script-driven production
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class ScriptLine:
    """One line of dialogue with its direction."""

    text: str
    start_sec: float
    end_sec: float | None = None
    emotion: dict[str, float] | str = "neutral"
    gesture: str | None = None
    speaker: str = ""

    def resolved_end(self, *, chars_per_sec: float = 7.0) -> float:
        if self.end_sec is not None:
            return self.end_sec
        vowels = max(1, len(text_to_vowels(self.text)))
        return self.start_sec + max(0.6, vowels / chars_per_sec)

    def emotion_mix(self) -> dict[str, float]:
        if isinstance(self.emotion, str):
            return parse_emotion_expression(self.emotion)
        return dict(self.emotion)


def parse_emotion_expression(expression: str) -> dict[str, float]:
    """Parse ``"joy 80% + surprise 20%"`` (or ``"joy"``) into a weight mix."""
    text = expression.strip()
    if not text:
        return {"neutral": 1.0}

    mix: dict[str, float] = {}
    for part in re.split(r"[+,、]", text):
        part = part.strip()
        if not part:
            continue
        match = re.match(r"([^\d%]+?)\s*(\d+(?:\.\d+)?)\s*%?$", part)
        if match:
            name = match.group(1).strip().lower()
            mix[name] = float(match.group(2))
        else:
            mix[part.lower()] = 100.0 if not mix else 50.0

    return mix or {"neutral": 1.0}


@dataclass(slots=True)
class ScriptResult:
    motion: VmdMotion
    lines: list[dict] = field(default_factory=list)
    total_frames: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total_frames": self.total_frames,
            "duration_sec_30fps": round(self.total_frames / 30.0, 2),
            "line_count": len(self.lines),
            "lines": self.lines,
            "morph_frame_count": len(self.motion.morph_frames),
            "bone_frame_count": len(self.motion.bone_frames),
            "warnings": self.warnings,
        }


def produce_from_script(
    lines: Sequence[ScriptLine],
    *,
    fps: int = 30,
    model_name: str = "",
    add_blinks: bool = True,
    add_gestures: bool = True,
    blink_seed: int | None = None,
) -> ScriptResult:
    """Turn a script into a full performance: lip-sync + emotion + gestures.

    This is the "台本一括プロデュース" entry point -- one call takes dialogue
    with emotional direction and returns a complete, layered VmdMotion.
    """
    from ..core import motion_builder as mb

    motion = VmdMotion(model_name=model_name)
    result = ScriptResult(motion=motion)

    for line in lines:
        end_sec = line.resolved_end()
        start_frame = int(round(line.start_sec * fps))
        end_frame = int(round(end_sec * fps))

        # 1. mouth
        vowels = text_to_vowels(line.text)
        phonemes = vowels_to_phonemes(vowels, line.start_sec, end_sec)
        for mf in phonemes_to_morph_frames(phonemes, fps=fps):
            motion.add_morph_frame(mf)

        # 2. expression
        try:
            for mf in emotion_to_morph_frames(line.emotion_mix(), start_frame, end_frame):
                motion.add_morph_frame(mf)
        except KeyError as exc:
            result.warnings.append(str(exc))

        # 3. body language
        if add_gestures and line.gesture:
            try:
                gesture = mb.build_gesture(line.gesture, start=start_frame,
                                           model_name=model_name)
                for bf in gesture.bone_frames:
                    motion.add_bone_frame(bf)
            except KeyError as exc:
                result.warnings.append(str(exc))

        result.lines.append({
            "speaker": line.speaker,
            "text": line.text,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "vowel_count": len(vowels),
            "emotion": line.emotion_mix(),
            "gesture": line.gesture,
        })

    result.total_frames = motion.max_frame

    if add_blinks and result.total_frames > 0:
        for mf in generate_blink_frames(result.total_frames, fps=fps, seed=blink_seed):
            motion.add_morph_frame(mf, replace=False)

    # Final safety pass: no morph group may exceed 1.0 at any single frame.
    enforce_morph_limits(motion)
    motion.sort()
    result.total_frames = motion.max_frame
    return result


def enforce_morph_limits(motion: VmdMotion, *, max_total: float = 1.0) -> int:
    """Clamp every frame's morph weights in place. Returns the number changed."""
    by_frame: dict[int, list[MorphFrame]] = {}
    for mf in motion.morph_frames:
        by_frame.setdefault(mf.frame, []).append(mf)

    adjusted = 0
    for frames in by_frame.values():
        weights = {mf.name: mf.weight for mf in frames}
        clamped = clamp_exclusive_morphs(weights, max_total=max_total)
        for mf in frames:
            new = clamped.get(mf.name, mf.weight)
            if abs(new - mf.weight) > 1e-6:
                mf.weight = new
                adjusted += 1
    return adjusted


def estimate_speech_duration(text: str, *, chars_per_sec: float = 7.0) -> float:
    """How long a line of dialogue takes to say (for auto-timing scripts)."""
    return max(0.6, len(text_to_vowels(text)) / chars_per_sec)
