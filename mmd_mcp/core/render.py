"""Rendering pipeline: MMD AVI output -> FFmpeg MP4/HEVC + audio merge.

Spec 4.4.  The workflow MMD forces on you is:

    MMD  --(File > Render to AVI)-->  huge uncompressed .avi  --(FFmpeg)-->  .mp4

MMD's own AVI writer is the only lossless path (its codec dropdown depends on
whatever VFW codecs happen to be installed on that machine, which is not
something we can rely on).  So we always ask MMD for raw/uncompressed AVI and
do the actual encoding in FFmpeg where the settings are reproducible.

This module is *pure planning plus subprocess*: it builds the render request,
validates the output path through the sandbox, requires user approval (rendering
is one of the five gated actions in the spec), and then shells out to FFmpeg.
It never drives MMD -- that is ``win32_gui.process_control``'s job.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from ..config import Config, get_config
from ..security import ApprovalRequired, ensure_readable, ensure_writable, get_approval_manager

__all__ = [
    "QUALITY_PRESETS",
    "RESOLUTION_PRESETS",
    "RenderRequest",
    "RenderResult",
    "FFmpegError",
    "find_ffmpeg",
    "probe_media",
    "build_ffmpeg_command",
    "encode_avi_to_mp4",
    "merge_audio",
    "render_pipeline",
    "batch_encode",
    "concat_videos",
    "extract_frames",
    "describe_render_options",
]


class FFmpegError(RuntimeError):
    """FFmpeg exited non-zero.  Carries the tail of stderr, which is the useful part."""

    def __init__(self, message: str, *, command: Sequence[str] | None = None, stderr: str = ""):
        super().__init__(message)
        self.command = list(command or [])
        self.stderr = stderr


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
#
# crf/preset pairs chosen for MMD content specifically: flat cel-shaded areas
# with hard edges compress extremely well, so low CRF numbers are affordable
# and visually worth it (banding in gradients is the usual failure mode).

QUALITY_PRESETS: dict[str, dict] = {
    "draft": {"codec": "libx264", "crf": 28, "preset": "veryfast", "pix_fmt": "yuv420p"},
    "preview": {"codec": "libx264", "crf": 23, "preset": "fast", "pix_fmt": "yuv420p"},
    "standard": {"codec": "libx264", "crf": 20, "preset": "medium", "pix_fmt": "yuv420p"},
    "high": {"codec": "libx264", "crf": 18, "preset": "slow", "pix_fmt": "yuv420p"},
    "archive": {"codec": "libx264", "crf": 14, "preset": "slower", "pix_fmt": "yuv444p"},
    "hevc": {"codec": "libx265", "crf": 22, "preset": "medium", "pix_fmt": "yuv420p"},
    "hevc_high": {"codec": "libx265", "crf": 18, "preset": "slow", "pix_fmt": "yuv420p10le"},
    "lossless": {"codec": "libx264", "crf": 0, "preset": "veryslow", "pix_fmt": "yuv444p"},
    "prores": {"codec": "prores_ks", "crf": None, "preset": None, "pix_fmt": "yuv422p10le"},
    "webm": {"codec": "libvpx-vp9", "crf": 30, "preset": None, "pix_fmt": "yuv420p"},
}

RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k": (3840, 2160),
    "vertical_720": (720, 1280),
    "vertical_1080": (1080, 1920),
    "square_1080": (1080, 1080),
}


# ---------------------------------------------------------------------------
# Requests / results
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RenderRequest:
    """Everything needed to turn an MMD AVI into a deliverable."""

    source_avi: Path
    output_path: Path
    audio_path: Path | None = None
    quality: str = "high"
    fps: int | None = None
    resolution: str | tuple[int, int] | None = None
    start_sec: float | None = None
    duration_sec: float | None = None
    audio_offset_sec: float = 0.0
    audio_codec: str = "aac"
    audio_bitrate: str = "320k"
    faststart: bool = True
    overwrite: bool = True
    extra_args: list[str] = field(default_factory=list)

    def resolved_size(self) -> tuple[int, int] | None:
        if self.resolution is None:
            return None
        if isinstance(self.resolution, str):
            key = self.resolution.strip().lower()
            if key not in RESOLUTION_PRESETS:
                raise KeyError(
                    f"unknown resolution {self.resolution!r}; "
                    f"available: {', '.join(sorted(RESOLUTION_PRESETS))}"
                )
            return RESOLUTION_PRESETS[key]
        w, h = self.resolution
        return int(w), int(h)

    def to_dict(self) -> dict:
        return {
            "source_avi": str(self.source_avi),
            "output_path": str(self.output_path),
            "audio_path": str(self.audio_path) if self.audio_path else None,
            "quality": self.quality,
            "fps": self.fps,
            "resolution": self.resolution,
            "start_sec": self.start_sec,
            "duration_sec": self.duration_sec,
            "audio_offset_sec": self.audio_offset_sec,
        }


@dataclass(slots=True)
class RenderResult:
    success: bool
    output_path: str = ""
    command: list[str] = field(default_factory=list)
    duration_sec: float = 0.0
    output_size_mb: float = 0.0
    stderr_tail: str = ""
    warnings: list[str] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "output_path": self.output_path,
            "command": self.command,
            "elapsed_sec": round(self.duration_sec, 2),
            "output_size_mb": round(self.output_size_mb, 2),
            "warnings": list(self.warnings),
            "message": self.message,
            "stderr_tail": self.stderr_tail[-2000:] if self.stderr_tail else "",
        }


# ---------------------------------------------------------------------------
# FFmpeg discovery / probing
# ---------------------------------------------------------------------------


def find_ffmpeg(config: Config | None = None, *, tool: str = "ffmpeg") -> Path | None:
    """Locate ffmpeg/ffprobe: config first, then PATH, then common install dirs."""

    cfg = config or get_config()
    configured = cfg.render.ffmpeg_path
    if configured:
        p = Path(configured)
        # Directory first: a directory also satisfies exists(), so testing
        # exists() earlier would hand back the *folder* as the executable and
        # every later subprocess call would die with "Permission denied".
        # Users very reasonably point this setting at C:/ffmpeg/bin.
        if p.is_dir():
            for ext in ("", ".exe"):
                candidate = p / f"{tool}{ext}"
                if candidate.exists():
                    return candidate
        else:
            if tool != "ffmpeg":
                candidate = p.with_name(tool + p.suffix)
                if candidate.exists():
                    return candidate
            if p.exists():
                return p

    found = shutil.which(tool)
    if found:
        return Path(found)

    for base in (
        Path("C:/ffmpeg/bin"),
        Path("C:/Program Files/ffmpeg/bin"),
        Path("/usr/bin"),
        Path("/usr/local/bin"),
        Path("/opt/homebrew/bin"),
    ):
        for ext in ("", ".exe"):
            candidate = base / f"{tool}{ext}"
            if candidate.exists():
                return candidate
    return None


def require_ffmpeg(config: Config | None = None, *, tool: str = "ffmpeg") -> Path:
    path = find_ffmpeg(config, tool=tool)
    if path is None:
        raise FFmpegError(
            f"{tool} not found. Install FFmpeg and either put it on PATH or set "
            f"render.ffmpeg_path in config.yaml (https://ffmpeg.org/download.html)."
        )
    return path


def probe_media(path: str | Path, config: Config | None = None) -> dict:
    """ffprobe wrapper returning duration / size / fps / streams.

    Used before encoding so we can warn about the classic mistakes -- audio
    shorter than video, an AVI MMD wrote at 30fps being encoded as 60, etc.
    """

    cfg = config or get_config()
    src = ensure_readable(Path(path), cfg)
    ffprobe = find_ffmpeg(cfg, tool="ffprobe")
    if ffprobe is None:
        return {"available": False, "path": str(src), "size_mb": src.stat().st_size / 1e6}

    cmd = [
        str(ffprobe), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(src),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {
            "available": True,
            "ok": False,
            "path": str(src),
            "error": proc.stderr.strip()[-500:],
        }

    data = json.loads(proc.stdout or "{}")
    fmt = data.get("format", {})
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)

    fps = None
    if video and video.get("r_frame_rate"):
        try:
            num, den = video["r_frame_rate"].split("/")
            fps = round(float(num) / float(den), 3) if float(den) else None
        except (ValueError, ZeroDivisionError):
            fps = None

    return {
        "available": True,
        "ok": True,
        "path": str(src),
        "duration_sec": float(fmt.get("duration", 0.0) or 0.0),
        "size_mb": float(fmt.get("size", 0) or 0) / 1e6,
        "format": fmt.get("format_name", ""),
        "video": None if not video else {
            "codec": video.get("codec_name"),
            "width": video.get("width"),
            "height": video.get("height"),
            "fps": fps,
            "frames": video.get("nb_frames"),
        },
        "audio": None if not audio else {
            "codec": audio.get("codec_name"),
            "sample_rate": audio.get("sample_rate"),
            "channels": audio.get("channels"),
        },
    }


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------


def build_ffmpeg_command(
    request: RenderRequest,
    *,
    config: Config | None = None,
    ffmpeg: str | Path | None = None,
) -> list[str]:
    """Assemble the FFmpeg argv.

    Kept separate from execution so it can be unit-tested without FFmpeg
    installed, and so the approval prompt can show the user the exact command
    that is about to run.  "Trust me" is not an approval UX.
    """

    cfg = config or get_config()
    quality_key = request.quality.strip().lower()
    if quality_key not in QUALITY_PRESETS:
        raise KeyError(
            f"unknown quality {request.quality!r}; available: {', '.join(sorted(QUALITY_PRESETS))}"
        )
    q = QUALITY_PRESETS[quality_key]

    exe = str(ffmpeg) if ffmpeg else str(require_ffmpeg(cfg))
    cmd: list[str] = [exe, "-hide_banner", "-loglevel", "warning", "-stats"]
    cmd.append("-y" if request.overwrite else "-n")

    # Input trimming goes before -i for fast seeking.
    if request.start_sec:
        cmd += ["-ss", f"{float(request.start_sec):.3f}"]
    cmd += ["-i", str(request.source_avi)]

    if request.audio_path:
        if request.audio_offset_sec:
            # itsoffset shifts the audio stream; negative pulls it earlier.
            cmd += ["-itsoffset", f"{float(request.audio_offset_sec):.3f}"]
        cmd += ["-i", str(request.audio_path)]

    if request.duration_sec:
        cmd += ["-t", f"{float(request.duration_sec):.3f}"]

    # --- video ---
    cmd += ["-c:v", q["codec"]]
    if q.get("crf") is not None:
        cmd += ["-crf", str(q["crf"])]
    if q.get("preset"):
        cmd += ["-preset", str(q["preset"])]
    if q.get("pix_fmt"):
        cmd += ["-pix_fmt", str(q["pix_fmt"])]

    fps = request.fps or cfg.render.fps
    if fps:
        cmd += ["-r", str(int(fps))]

    size = request.resolved_size()
    if size:
        # Even dimensions are mandatory for yuv420p; MMD lets you render odd sizes.
        w, h = (size[0] // 2) * 2, (size[1] // 2) * 2
        cmd += ["-vf", f"scale={w}:{h}:flags=lanczos"]

    # --- audio ---
    if request.audio_path:
        cmd += ["-c:a", request.audio_codec, "-b:a", request.audio_bitrate]
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]
        # MMD AVIs are silent, but be explicit: stop at the shorter stream so a
        # long backing track does not leave seconds of frozen final frame.
        cmd += ["-shortest"]
    else:
        cmd += ["-an"]

    if request.faststart and str(request.output_path).lower().endswith((".mp4", ".m4v", ".mov")):
        cmd += ["-movflags", "+faststart"]

    cmd += list(request.extra_args)
    cmd.append(str(request.output_path))
    return cmd


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _run_ffmpeg(
    cmd: Sequence[str],
    *,
    timeout_sec: float | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[int, str]:
    started = time.time()
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            if progress_callback and ("frame=" in line or "time=" in line):
                progress_callback(line.strip())
            if timeout_sec and (time.time() - started) > timeout_sec:
                proc.kill()
                raise FFmpegError(
                    f"ffmpeg exceeded timeout of {timeout_sec}s",
                    command=cmd,
                    stderr="".join(lines[-40:]),
                )
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
    return proc.returncode, "".join(lines)


def encode_avi_to_mp4(
    request: RenderRequest,
    *,
    config: Config | None = None,
    approval_token: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
    timeout_sec: float | None = None,
) -> RenderResult:
    """The main entry point: validate, get approval, encode, report.

    Approval is mandatory (spec 5): a render can run for an hour and overwrite
    an existing deliverable, so it is never allowed to start unattended.
    """

    cfg = config or get_config()
    source = ensure_readable(Path(request.source_avi), cfg)
    output = ensure_writable(Path(request.output_path), cfg)
    audio = ensure_readable(Path(request.audio_path), cfg) if request.audio_path else None

    request = RenderRequest(
        source_avi=source,
        output_path=output,
        audio_path=audio,
        quality=request.quality,
        fps=request.fps,
        resolution=request.resolution,
        start_sec=request.start_sec,
        duration_sec=request.duration_sec,
        audio_offset_sec=request.audio_offset_sec,
        audio_codec=request.audio_codec,
        audio_bitrate=request.audio_bitrate,
        faststart=request.faststart,
        overwrite=request.overwrite,
        extra_args=list(request.extra_args),
    )

    cmd = build_ffmpeg_command(request, config=cfg)

    manager = get_approval_manager()
    manager.guard(
        "render",
        summary=f"Encode {source.name} -> {output.name} ({request.quality})",
        approval_token=approval_token,
        source=str(source),
        output=str(output),
        audio=str(audio) if audio else None,
        quality=request.quality,
        command=" ".join(cmd),
    )

    warnings: list[str] = []
    src_info = probe_media(source, cfg)
    if src_info.get("ok"):
        vid = src_info.get("video") or {}
        src_fps = vid.get("fps")
        target_fps = request.fps or cfg.render.fps
        if src_fps and target_fps and abs(src_fps - target_fps) > 0.5:
            warnings.append(
                f"Source AVI is {src_fps}fps but encoding at {target_fps}fps; "
                "frames will be duplicated or dropped. Match render.fps to MMD's output."
            )
        if audio:
            a_info = probe_media(audio, cfg)
            if a_info.get("ok"):
                dv = src_info.get("duration_sec", 0.0)
                da = a_info.get("duration_sec", 0.0)
                if dv and da and abs(dv - da) > 1.0:
                    warnings.append(
                        f"Video is {dv:.1f}s but audio is {da:.1f}s "
                        "(-shortest will truncate to the shorter one)."
                    )

    started = time.time()
    code, log = _run_ffmpeg(cmd, timeout_sec=timeout_sec, progress_callback=progress_callback)
    elapsed = time.time() - started

    if code != 0:
        return RenderResult(
            success=False,
            output_path=str(output),
            command=cmd,
            duration_sec=elapsed,
            stderr_tail=log,
            warnings=warnings,
            message=f"ffmpeg exited with code {code}",
        )

    size_mb = output.stat().st_size / 1e6 if output.exists() else 0.0
    if not cfg.render.keep_intermediate_avi and source.suffix.lower() == ".avi":
        warnings.append(
            f"Intermediate AVI kept at {source}. "
            "Set render.keep_intermediate_avi=false handling in your own cleanup step "
            "if you want it removed -- we never delete user files automatically."
        )

    return RenderResult(
        success=True,
        output_path=str(output),
        command=cmd,
        duration_sec=elapsed,
        output_size_mb=size_mb,
        stderr_tail=log[-2000:],
        warnings=warnings,
        message=f"Encoded {output.name} ({size_mb:.1f} MB) in {elapsed:.1f}s",
    )


def merge_audio(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    *,
    offset_sec: float = 0.0,
    copy_video: bool = True,
    config: Config | None = None,
    approval_token: str | None = None,
) -> RenderResult:
    """Mux audio onto an already-encoded video without re-encoding the video."""

    cfg = config or get_config()
    video = ensure_readable(Path(video_path), cfg)
    audio = ensure_readable(Path(audio_path), cfg)
    output = ensure_writable(Path(output_path), cfg)

    exe = str(require_ffmpeg(cfg))
    cmd = [exe, "-hide_banner", "-loglevel", "warning", "-stats", "-y", "-i", str(video)]
    if offset_sec:
        cmd += ["-itsoffset", f"{float(offset_sec):.3f}"]
    cmd += ["-i", str(audio)]
    cmd += ["-c:v", "copy" if copy_video else cfg.render.video_codec]
    cmd += ["-c:a", cfg.render.audio_codec, "-b:a", cfg.render.audio_bitrate]
    cmd += ["-map", "0:v:0", "-map", "1:a:0", "-shortest", str(output)]

    get_approval_manager().guard(
        "render",
        summary=f"Merge audio {audio.name} into {video.name}",
        approval_token=approval_token,
        command=" ".join(cmd),
    )

    started = time.time()
    code, log = _run_ffmpeg(cmd)
    elapsed = time.time() - started
    if code != 0:
        return RenderResult(
            success=False, output_path=str(output), command=cmd,
            duration_sec=elapsed, stderr_tail=log, message=f"ffmpeg exited with code {code}",
        )
    return RenderResult(
        success=True,
        output_path=str(output),
        command=cmd,
        duration_sec=elapsed,
        output_size_mb=output.stat().st_size / 1e6 if output.exists() else 0.0,
        message=f"Merged audio into {output.name}",
    )


def render_pipeline(
    source_avi: str | Path,
    output_path: str | Path,
    *,
    audio_path: str | Path | None = None,
    quality: str = "high",
    fps: int | None = None,
    resolution: str | tuple[int, int] | None = None,
    config: Config | None = None,
    approval_token: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> dict:
    """Convenience wrapper returning a plain dict for the MCP tool layer."""

    request = RenderRequest(
        source_avi=Path(source_avi),
        output_path=Path(output_path),
        audio_path=Path(audio_path) if audio_path else None,
        quality=quality,
        fps=fps,
        resolution=resolution,
    )
    try:
        result = encode_avi_to_mp4(
            request,
            config=config,
            approval_token=approval_token,
            progress_callback=progress_callback,
        )
    except ApprovalRequired as exc:
        return exc.request.to_payload()
    return result.to_dict()


def batch_encode(
    jobs: Sequence[RenderRequest],
    *,
    config: Config | None = None,
    approval_token: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
    stop_on_error: bool = False,
) -> dict:
    """Encode several AVIs under a single approval.

    One approval for the batch, not one per file -- a 40-shot PV would otherwise
    turn the safety feature into an interrogation.
    """

    cfg = config or get_config()
    get_approval_manager().guard(
        "render",
        summary=f"Batch encode {len(jobs)} file(s)",
        approval_token=approval_token,
        outputs=[str(j.output_path) for j in jobs],
    )

    results: list[dict] = []
    token = None
    manager = get_approval_manager()
    if manager.requires("render"):
        # Pre-authorise the individual encodes so each one does not re-prompt.
        req = manager.request("render", f"Batch child encodes ({len(jobs)})")
        manager.approve(req.token)
        token = req.token

    for i, job in enumerate(jobs, start=1):
        if progress_callback:
            progress_callback(f"[{i}/{len(jobs)}] {Path(job.source_avi).name}")
        try:
            if token and manager.requires("render"):
                child = manager.request("render", f"encode {Path(job.output_path).name}")
                manager.approve(child.token)
                child_token = child.token
            else:
                child_token = None
            res = encode_avi_to_mp4(
                job, config=cfg, approval_token=child_token,
                progress_callback=progress_callback,
            )
            results.append(res.to_dict())
            if not res.success and stop_on_error:
                break
        except Exception as exc:  # noqa: BLE001 - a batch must survive one bad file
            results.append({"success": False, "output_path": str(job.output_path), "message": str(exc)})
            if stop_on_error:
                break

    succeeded = sum(1 for r in results if r.get("success"))
    return {
        "total": len(jobs),
        "succeeded": succeeded,
        "failed": len(results) - succeeded,
        "results": results,
    }


def concat_videos(
    inputs: Sequence[str | Path],
    output_path: str | Path,
    *,
    config: Config | None = None,
    approval_token: str | None = None,
    reencode: bool = False,
) -> RenderResult:
    """Join clips with the concat demuxer (stream copy) or by re-encoding.

    Stream copy is instant but requires identical codec parameters, which holds
    when every clip came out of our own ``encode_avi_to_mp4`` with the same
    quality preset.  Mixed sources need ``reencode=True``.
    """

    cfg = config or get_config()
    srcs = [ensure_readable(Path(p), cfg) for p in inputs]
    if not srcs:
        raise ValueError("no input videos given")
    output = ensure_writable(Path(output_path), cfg)

    list_file = output.with_suffix(".concat.txt")
    list_file = ensure_writable(list_file, cfg)
    list_file.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in srcs) + "\n", encoding="utf-8"
    )

    exe = str(require_ffmpeg(cfg))
    cmd = [
        exe, "-hide_banner", "-loglevel", "warning", "-stats", "-y",
        "-f", "concat", "-safe", "0", "-i", str(list_file),
    ]
    if reencode:
        q = QUALITY_PRESETS["high"]
        cmd += ["-c:v", q["codec"], "-crf", str(q["crf"]), "-preset", q["preset"],
                "-pix_fmt", q["pix_fmt"], "-c:a", cfg.render.audio_codec]
    else:
        cmd += ["-c", "copy"]
    cmd.append(str(output))

    get_approval_manager().guard(
        "render",
        summary=f"Concatenate {len(srcs)} clips -> {output.name}",
        approval_token=approval_token,
        command=" ".join(cmd),
    )

    started = time.time()
    code, log = _run_ffmpeg(cmd)
    elapsed = time.time() - started
    try:
        list_file.unlink()
    except OSError:
        pass

    if code != 0:
        return RenderResult(
            success=False, output_path=str(output), command=cmd, duration_sec=elapsed,
            stderr_tail=log,
            message=(
                f"ffmpeg exited with code {code}. "
                "If the clips came from different encoders, retry with reencode=True."
            ),
        )
    return RenderResult(
        success=True, output_path=str(output), command=cmd, duration_sec=elapsed,
        output_size_mb=output.stat().st_size / 1e6 if output.exists() else 0.0,
        message=f"Concatenated {len(srcs)} clips into {output.name}",
    )


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    frames: Sequence[int] | None = None,
    every_n_seconds: float | None = None,
    fps: int = 30,
    config: Config | None = None,
) -> dict:
    """Pull still frames out for the vision-feedback loop (spec 4.5).

    This is read-mostly and cheap, so it is deliberately *not* approval-gated --
    the vision loop needs to run tens of these without pestering the user.
    """

    cfg = config or get_config()
    src = ensure_readable(Path(video_path), cfg)
    out_dir = ensure_writable(Path(output_dir) / ".keep", cfg).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = str(require_ffmpeg(cfg))

    written: list[str] = []
    if frames:
        for f in frames:
            ts = float(f) / float(fps)
            target = ensure_writable(out_dir / f"frame_{int(f):06d}.png", cfg)
            cmd = [
                exe, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{ts:.3f}", "-i", str(src), "-frames:v", "1", str(target),
            ]
            code, log = _run_ffmpeg(cmd)
            if code == 0 and target.exists():
                written.append(str(target))
    else:
        interval = every_n_seconds or 1.0
        pattern = out_dir / "frame_%06d.png"
        cmd = [
            exe, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
            "-vf", f"fps=1/{float(interval):.4f}", str(pattern),
        ]
        code, log = _run_ffmpeg(cmd)
        if code == 0:
            written = sorted(str(p) for p in out_dir.glob("frame_*.png"))

    return {
        "success": bool(written),
        "output_dir": str(out_dir),
        "count": len(written),
        "files": written[:200],
    }


def describe_render_options() -> dict:
    """Reference material for the LLM so it stops inventing codec names."""

    return {
        "quality_presets": {
            name: {
                "codec": spec["codec"],
                "crf": spec.get("crf"),
                "preset": spec.get("preset"),
            }
            for name, spec in sorted(QUALITY_PRESETS.items())
        },
        "resolution_presets": {k: list(v) for k, v in sorted(RESOLUTION_PRESETS.items())},
        "workflow": [
            "1. In MMD: File > Render to AVI. Choose 'Uncompressed' or a lossless codec.",
            "2. Note the frame rate MMD used (usually 30 or 60).",
            "3. Call render_video() with the AVI path, the audio WAV and a quality preset.",
            "4. FFmpeg produces the MP4 with audio muxed and faststart applied.",
        ],
        "notes": [
            "Uncompressed AVI is enormous (~1 GB per 10s at 1080p60). Keep disk free.",
            "Rendering is approval-gated: the tool returns approval_required first.",
            "Set render.fps in config.yaml to match MMD's AVI output or frames get duplicated.",
        ],
    }
