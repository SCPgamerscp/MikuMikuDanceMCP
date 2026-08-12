"""Tempo detection and beat -> frame mapping.

librosa does the heavy lifting when it is installed. When it isn't, we fall
back to an onset-energy autocorrelation over raw PCM read with the stdlib
``wave`` module -- less accurate, but it keeps the whole beat-sync feature
working on a bare install, which matters because ``pip install librosa`` pulls
in a very large dependency tree.
"""

from __future__ import annotations

import math
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass(slots=True)
class BeatMap:
    """Tempo analysis of one audio file, expressed in MMD frames."""

    path: str
    bpm: float = 0.0
    duration_sec: float = 0.0
    fps: int = 30
    beat_times: list[float] = field(default_factory=list)
    downbeat_times: list[float] = field(default_factory=list)
    onset_times: list[float] = field(default_factory=list)
    beats_per_bar: int = 4
    backend: str = "fallback"
    confidence: float = 0.0

    # ------------------------------------------------------------- frames
    @property
    def beat_frames(self) -> list[int]:
        return [int(round(t * self.fps)) for t in self.beat_times]

    @property
    def downbeat_frames(self) -> list[int]:
        return [int(round(t * self.fps)) for t in self.downbeat_times]

    @property
    def onset_frames(self) -> list[int]:
        return [int(round(t * self.fps)) for t in self.onset_times]

    @property
    def frames_per_beat(self) -> float:
        return (60.0 / self.bpm) * self.fps if self.bpm > 0 else 0.0

    @property
    def total_frames(self) -> int:
        return int(round(self.duration_sec * self.fps))

    def nearest_beat_frame(self, frame: int) -> int:
        """Snap an arbitrary frame to the closest beat -- the core of beat-sync."""
        if not self.beat_frames:
            return frame
        return min(self.beat_frames, key=lambda b: abs(b - frame))

    def subdivide(self, division: int = 2) -> list[int]:
        """Frames at 1/*division* of a beat (e.g. 2 -> eighth notes)."""
        if len(self.beat_frames) < 2 or division < 1:
            return self.beat_frames
        out: list[int] = []
        for a, b in zip(self.beat_frames, self.beat_frames[1:]):
            for d in range(division):
                out.append(int(round(a + (b - a) * d / division)))
        out.append(self.beat_frames[-1])
        return out

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "bpm": round(self.bpm, 2),
            "duration_sec": round(self.duration_sec, 3),
            "fps": self.fps,
            "total_frames": self.total_frames,
            "frames_per_beat": round(self.frames_per_beat, 3),
            "beat_count": len(self.beat_times),
            "beat_frames": self.beat_frames[:256],
            "downbeat_frames": self.downbeat_frames[:64],
            "beats_per_bar": self.beats_per_bar,
            "backend": self.backend,
            "confidence": round(self.confidence, 3),
        }


# ---------------------------------------------------------------------------
# librosa path
# ---------------------------------------------------------------------------

def _analyze_librosa(path: str, fps: int, beats_per_bar: int) -> BeatMap:
    import librosa  # type: ignore[import-not-found]
    import numpy as np

    y, sr = librosa.load(path, sr=None, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))

    tempo, beat_indices = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    beat_times = librosa.frames_to_time(beat_indices, sr=sr).tolist()
    onset_times = librosa.onset.onset_detect(y=y, sr=sr, units="time").tolist()

    bpm = float(np.atleast_1d(tempo)[0])

    # Downbeats: pick the beat in each bar with the highest onset strength.
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    downbeats: list[float] = []
    if beat_times and beats_per_bar > 0:
        strengths = []
        for t in beat_times:
            idx = int(librosa.time_to_frames(t, sr=sr))
            strengths.append(float(onset_env[idx]) if 0 <= idx < len(onset_env) else 0.0)
        offset = 0
        if strengths:
            bar_scores = [
                sum(strengths[i::beats_per_bar]) for i in range(min(beats_per_bar, len(strengths)))
            ]
            offset = int(max(range(len(bar_scores)), key=lambda i: bar_scores[i]))
        downbeats = beat_times[offset::beats_per_bar]

    intervals = [b - a for a, b in zip(beat_times, beat_times[1:])]
    confidence = 0.5
    if intervals:
        mean = sum(intervals) / len(intervals)
        variance = sum((i - mean) ** 2 for i in intervals) / len(intervals)
        confidence = max(0.0, min(1.0, 1.0 - math.sqrt(variance) / max(mean, 1e-6)))

    return BeatMap(
        path=str(path),
        bpm=bpm,
        duration_sec=duration,
        fps=fps,
        beat_times=beat_times,
        downbeat_times=downbeats,
        onset_times=onset_times,
        beats_per_bar=beats_per_bar,
        backend="librosa",
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# stdlib fallback
# ---------------------------------------------------------------------------

def read_wav_mono(path: str, *, max_seconds: float = 600.0) -> tuple[list[float], int]:
    """Read a PCM .wav into a mono float list using only the stdlib."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        frames = min(wf.getnframes(), int(rate * max_seconds))
        raw = wf.readframes(frames)

    if width == 1:
        fmt, scale, offset = "B", 128.0, -128.0
    elif width == 2:
        fmt, scale, offset = "h", 32768.0, 0.0
    elif width == 4:
        fmt, scale, offset = "i", 2147483648.0, 0.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes")

    count = len(raw) // struct.calcsize(fmt)
    samples = struct.unpack(f"<{count}{fmt}", raw[: count * struct.calcsize(fmt)])

    if channels > 1:
        mono = [
            (sum(samples[i : i + channels]) / channels + offset) / scale
            for i in range(0, count - channels + 1, channels)
        ]
    else:
        mono = [(s + offset) / scale for s in samples]
    return mono, rate


def _envelope(samples: Sequence[float], sr: int, hop_sec: float = 0.01) -> tuple[list[float], float]:
    """RMS energy envelope, plus the seconds-per-hop."""
    hop = max(1, int(sr * hop_sec))
    env: list[float] = []
    for i in range(0, len(samples) - hop, hop):
        chunk = samples[i : i + hop]
        env.append(math.sqrt(sum(s * s for s in chunk) / len(chunk)))
    return env, hop / sr


def _analyze_fallback(path: str, fps: int, beats_per_bar: int) -> BeatMap:
    samples, sr = read_wav_mono(path)
    duration = len(samples) / float(sr) if sr else 0.0
    env, hop_sec = _envelope(samples, sr)

    if len(env) < 8:
        return BeatMap(path=str(path), duration_sec=duration, fps=fps, backend="fallback")

    # Onset strength = positive first difference of the energy envelope.
    flux = [max(0.0, env[i] - env[i - 1]) for i in range(1, len(env))]
    mean_flux = sum(flux) / len(flux)
    threshold = mean_flux * 1.6

    onsets: list[float] = []
    min_gap = int(0.08 / hop_sec)
    last = -min_gap
    for i, value in enumerate(flux):
        if value > threshold and i - last >= min_gap:
            onsets.append((i + 1) * hop_sec)
            last = i

    # Autocorrelate the flux to find the dominant period within 60-200 BPM.
    min_lag = int((60.0 / 200.0) / hop_sec)
    max_lag = int((60.0 / 60.0) / hop_sec)
    best_lag, best_score = 0, 0.0
    for lag in range(max(1, min_lag), min(max_lag, len(flux) - 1)):
        score = sum(flux[i] * flux[i + lag] for i in range(0, len(flux) - lag, 2))
        if score > best_score:
            best_lag, best_score = lag, score

    bpm = 60.0 / (best_lag * hop_sec) if best_lag else 0.0

    beat_times: list[float] = []
    if bpm > 0:
        period = 60.0 / bpm
        phase = onsets[0] % period if onsets else 0.0
        t = phase
        while t < duration:
            beat_times.append(t)
            t += period

    total_flux = sum(flux) or 1.0
    confidence = min(1.0, best_score / (total_flux * max(1.0, len(flux) / 4)))

    return BeatMap(
        path=str(path),
        bpm=bpm,
        duration_sec=duration,
        fps=fps,
        beat_times=beat_times,
        downbeat_times=beat_times[::beats_per_bar] if beat_times else [],
        onset_times=onsets,
        beats_per_bar=beats_per_bar,
        backend="fallback",
        confidence=confidence,
    )


def analyze_audio(
    path: str,
    *,
    fps: int = 30,
    beats_per_bar: int = 4,
    prefer_librosa: bool = True,
) -> BeatMap:
    """Detect BPM, beats and onsets, mapped onto MMD's frame grid."""
    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if prefer_librosa:
        try:
            return _analyze_librosa(str(audio_path), fps, beats_per_bar)
        except ImportError:
            pass
        except Exception as exc:  # pragma: no cover - corrupt files etc.
            fallback = _analyze_fallback(str(audio_path), fps, beats_per_bar)
            fallback.backend = f"fallback (librosa failed: {exc})"
            return fallback

    if audio_path.suffix.lower() != ".wav":
        raise RuntimeError(
            f"Without librosa only .wav is supported (got {audio_path.suffix}). "
            "Install with: pip install 'mmd-mcp-server[audio]', or convert the "
            "file to WAV first."
        )
    return _analyze_fallback(str(audio_path), fps, beats_per_bar)


# ---------------------------------------------------------------------------
# Beat-driven timing helpers
# ---------------------------------------------------------------------------

def quantize_frames(frames: Sequence[int], beatmap: BeatMap, *, division: int = 1) -> list[int]:
    """Snap keyframe times onto the beat grid (or a subdivision of it)."""
    grid = beatmap.subdivide(division) if division > 1 else beatmap.beat_frames
    if not grid:
        return list(frames)
    return [min(grid, key=lambda g: abs(g - f)) for f in frames]


def generate_beat_accents(
    beatmap: BeatMap,
    *,
    accent_every: int = 4,
    limit: int | None = None,
) -> list[dict]:
    """Choreography anchor points: which frames deserve a strong pose change."""
    accents: list[dict] = []
    for i, frame in enumerate(beatmap.beat_frames):
        is_downbeat = (i % accent_every) == 0
        accents.append({
            "frame": frame,
            "beat_index": i,
            "bar": i // beatmap.beats_per_bar,
            "strength": "strong" if is_downbeat else "weak",
            "time_sec": round(frame / beatmap.fps, 3),
        })
        if limit and len(accents) >= limit:
            break
    return accents


def section_boundaries(beatmap: BeatMap, *, bars_per_section: int = 8) -> list[int]:
    """Guess intro/verse/chorus boundaries from the bar grid."""
    per_section = bars_per_section * beatmap.beats_per_bar
    return [f for i, f in enumerate(beatmap.beat_frames) if i % per_section == 0]
