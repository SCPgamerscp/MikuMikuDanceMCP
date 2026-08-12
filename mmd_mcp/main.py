"""MCP server entry point (stdio / SSE).

Run it:

    mmd-mcp serve                 # stdio, for Claude Desktop / Cursor / etc.
    mmd-mcp serve --transport sse # SSE, for HTTP clients
    python -m mmd_mcp.main        # same as stdio

The MCP SDK is an **optional** dependency.  That is deliberate: everything below
:mod:`mmd_mcp.mcp_tools` is a normal Python library and its full test suite runs
without ``mcp`` installed.  If you import this module without the SDK you get a
clear install instruction instead of an ImportError halfway through startup.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Callable

from .config import Config, get_config
from .security import SecurityError, get_approval_manager

__all__ = [
    "SERVER_NAME",
    "SERVER_INSTRUCTIONS",
    "get_mmd_guidelines",
    "list_capabilities",
    "request_approval",
    "approve_action",
    "reject_action",
    "list_pending_approvals",
    "server_info",
    "build_server",
    "run_stdio",
    "run_sse",
    "main",
]

SERVER_NAME = "mmd-mcp-server"

SERVER_INSTRUCTIONS = """\
MikuMikuDance control server. You can create motion (.vmd), read models (.pmx),
inspect projects (.pmm), do camera work, lighting, MME effects, lip-sync from
text or audio, multi-character staging, and video rendering.

Start here:
  * get_mmd_guidelines()  -- how to work with MMD correctly. Read this first.
  * list_capabilities()   -- the full vocabulary: poses, gestures, presets, easings.

Two tiers of tools. Prefer the high-level ones:
  * High level: generate_motion, produce_script, produce_pv, generate_camera_work,
    generate_lighting, retarget_to_model, stage_scene, render_video.
  * Low level:  add_bone_keyframe, set_interpolation, set_light, solve_ik_chain.

Working model: generation is free and returns a *handle* held in memory.
Nothing touches disk until you call save_motion(), which requires user approval.

Approval protocol: critical tools (file write, project update, render, process
launch, pose fix) return {"status": "approval_required", "approval_token": ...}.
Show the user the summary, and when they agree, re-call the SAME tool with
approval_token= set. Never try to work around this.

Ask, do not guess. If the user names an asset ambiguously, resolve_asset_reference()
returns candidates -- show them and let the user choose. If a request is
underspecified (which model? how long? what mood?), ask a short question first.
"""


# ---------------------------------------------------------------------------
# Self-help / introspection tools
# ---------------------------------------------------------------------------


def get_mmd_guidelines(topic: str | None = None) -> dict:
    """How to drive MMD correctly.  Read this before your first motion.

    ``topic``: coordinates, motion, morphs, camera, lighting, physics, render,
    assets, approval, workflow, pitfalls.  Omit for everything.
    """

    guidelines: dict[str, Any] = {
        "coordinates": {
            "system": "Left-handed, Y up, +Z into the screen (away from the viewer).",
            "units": "1 unit is roughly 8 cm. A default Miku is about 20 units tall.",
            "rotation": "Euler degrees in MMD's YXZ order (yaw, then pitch, then roll).",
            "fps": "MMD's timeline is 30 fps. Frame 30 == 1 second.",
            "ground": "Y=0 is the floor. Feet sit slightly above it (ankle height ~1.2).",
        },
        "motion": {
            "interpolation": (
                "Every bone key carries 4 Bezier control points per channel (X, Y, Z, "
                "rotation) in a 0-127 integer domain -- the same numbers MMD's "
                "interpolation graph shows. Use easing preset names unless you need exact control."
            ),
            "key_every_bone": (
                "When you pose a character, key EVERY bone you have touched at EVERY "
                "step. If you key an arm at frame 0 and 60 but the leg only at 0, the "
                "leg holds while the arm moves and the pose falls apart."
            ),
            "smart_vs_simple": (
                "Rotations should interpolate with Slerp (smart). Lerp/Nlerp is only "
                "correct for morphs and small angles -- it makes large rotations "
                "speed up through the middle."
            ),
            "cleanup": (
                "Generated motion usually wants cleanup_motion(): it removes jitter, "
                "fixes gimbal-lock rotation jumps and decimates redundant keys."
            ),
            "ik": (
                "Foot IK (左足ＩＫ/右足ＩＫ) drives the legs. If you rotate 足/ひざ "
                "directly while foot IK keys exist, IK wins and your rotation is ignored."
            ),
        },
        "morphs": {
            "vowels": "Mouth shapes are あ い う え お. Lip-sync keys these.",
            "exclusivity": (
                "Mouth vowel weights must total <= 1.0. あ=1.0 plus い=1.0 physically "
                "tears the face mesh. add_morph_keyframe() clamps this by default."
            ),
            "zero_the_others": (
                "When you open one vowel, explicitly zero the other four at the same "
                "frame -- otherwise the previous shape lingers and the mouth turns to mush."
            ),
            "emotion_mix": (
                "Emotions accept a mix: 'joy 80% + surprise 20%'. That is converted to "
                "morph weights preserving the ratio."
            ),
            "blinks": "Add random blinks (まばたき) or the character looks dead.",
        },
        "camera": {
            "keys": (
                "A camera key is (distance, look-at position, rotation, fov). The camera "
                "sits *distance* units behind the look-at point along the rotation -- it "
                "is not a position. This indirection is why hand-authoring camera VMDs hurts."
            ),
            "cuts": (
                "Cut on musical downbeats. Pass audio_path to generate_camera_work() and "
                "the cuts land on the beat, which is the difference between edited and mechanical."
            ),
            "model_name": (
                "Camera and lighting VMDs use the model name 'カメラ・照明' and load onto "
                "MMD's camera/light track, not onto a model."
            ),
        },
        "lighting": {
            "native": "MMD has ONE directional light: an RGB colour plus a direction vector.",
            "gradients": (
                "Light keys interpolate linearly with no Bezier handles, so a sunset needs "
                "many sampled keys. generate_lighting() does the sampling."
            ),
            "mme": (
                "MME effect state lives in .emm and .fx files, not in the VMD. MME tools "
                "return an application checklist for you or the user to apply in MMD."
            ),
            "conflicts": (
                "Do not stack Ray-MMD with Diffusion or AutoLuminous -- Ray-MMD already "
                "handles bloom and emissive, and doubling blows out highlights."
            ),
        },
        "physics": {
            "authority": (
                "MMD's Bullet physics is authoritative. This server never silently "
                "overrides it. check_pose() returns a *proposal*; nothing is applied "
                "until the user approves."
            ),
            "external_parent": (
                "外部親 (external parent) state lives in the .pmm, so hand-offs and props "
                "come back as an ordered registration checklist, not as VMD keys."
            ),
            "gravity": "Gravity is native (acceleration + direction). Wind is not -- it is advisory.",
        },
        "render": {
            "workflow": (
                "1) In MMD: File > Render to AVI, uncompressed. 2) Note the fps MMD used. "
                "3) render_video(avi, out.mp4, audio_path=...). FFmpeg does the encoding "
                "so the settings are reproducible."
            ),
            "disk": "Uncompressed AVI is ~1 GB per 10 s at 1080p60. Check free space first.",
            "fps_mismatch": (
                "Set render.fps in config.yaml to match MMD's AVI output, or frames get "
                "duplicated/dropped."
            ),
        },
        "assets": {
            "user_choice_wins": (
                "If the user names a model or motion, use their choice verbatim. Never "
                "substitute a search result for an explicit instruction."
            ),
            "ambiguity": (
                "When resolve_asset_reference() returns several candidates, show them to "
                "the user and ask. Do not pick one."
            ),
            "index_first": "Call build_asset_index() once before searching a new library.",
            "compatibility": (
                "check_model_motion_compatibility() before loading a motion onto a model. "
                "If the verdict is needs_retarget, call retarget_to_model()."
            ),
        },
        "approval": {
            "gated_actions": sorted(get_config().approval.require_for),
            "protocol": (
                "The tool returns {'status':'approval_required','approval_token':...}. "
                "Show summary+details to the user. On yes, re-call the same tool with "
                "approval_token=. Tokens are single-use and expire."
            ),
            "sandbox": (
                "All writes are confined to the workspace folders in config.yaml. A path "
                "outside them is refused -- that is not a bug to work around."
            ),
        },
        "workflow": [
            "1. get_mmd_guidelines() and list_capabilities() to ground yourself.",
            "2. If the request is vague, ask one short clarifying question.",
            "3. build_asset_index() / search_assets() to find the model and audio.",
            "4. Generate: produce_script / generate_motion / generate_camera_work / generate_lighting.",
            "5. check_motion_quality() then cleanup_motion() on the handle.",
            "6. save_motion() -- this asks the user for approval.",
            "7. Tell the user which .vmd goes on the model and which on カメラ・照明.",
            "8. After they render an AVI in MMD, render_video() to get the MP4.",
        ],
        "pitfalls": [
            "Keying only some bones of a pose -> limbs drift. Key all of them at every step.",
            "Rotating 足/ひざ while foot IK keys exist -> IK overrides you.",
            "Mouth morphs summing over 1.0 -> visible face mesh tearing.",
            "Forgetting to zero other vowels -> mushy lip-sync.",
            "Loading a camera VMD onto a model (or vice versa) -> nothing happens.",
            "Non-standard rigs (VRoid, Mixamo, Biped) -> normalize_name() or retarget first.",
            "Re-serializing a .pmm -> corrupts the project. Only length-preserving patches are done.",
            "Encoding at the wrong fps -> duplicated or dropped frames.",
        ],
    }

    if topic:
        key = topic.strip().lower()
        if key not in guidelines:
            return {
                "ok": False,
                "error": f"unknown topic {topic!r}",
                "available_topics": sorted(guidelines),
            }
        return {"ok": True, "topic": key, "guidelines": guidelines[key]}

    return {
        "ok": True,
        "topics": sorted(guidelines),
        "guidelines": guidelines,
        "server_instructions": SERVER_INSTRUCTIONS,
    }


def list_capabilities(category: str | None = None) -> dict:
    """The full vocabulary: poses, gestures, easings, presets, formations, bones.

    Call this instead of guessing preset names -- every generator validates its
    input against these lists and will tell you the options anyway, but reading
    them up front saves a round trip.
    """

    from .core import bone_names as bn
    from .core import camera, lighting, math_3d, motion_builder, render, scene

    caps: dict[str, Any] = {
        "gestures": sorted(motion_builder.GESTURE_BUILDERS),
        "poses": sorted(motion_builder.POSE_LIBRARY),
        "easings": sorted(math_3d.EASING_PRESETS),
        "camera_shots": sorted(camera.SHOT_PRESETS),
        "camera_styles": sorted(camera.SEQUENCE_STYLES),
        "light_presets": sorted(lighting.LIGHT_PRESETS),
        "light_gradients": sorted(lighting.GRADIENT_PRESETS),
        "mme_presets": sorted(lighting.MME_PRESETS),
        "gravity_presets": sorted(lighting.GRAVITY_PRESETS),
        "environment_scenarios": [
            "indoor", "still", "outdoor_breeze", "storm", "underwater", "space",
        ],
        "formations": sorted(scene.FORMATION_PRESETS),
        "gaze_modes": ["mutual", "one_way", "glance", "avoid"],
        "emotions": sorted(bn.EMOTION_MORPHS),
        "bone_groups": sorted(bn.BODY_GROUPS),
        "morph_groups": sorted(bn.EXCLUSIVE_MORPH_GROUPS),
        "render_quality": sorted(render.QUALITY_PRESETS),
        "render_resolutions": sorted(render.RESOLUTION_PRESETS),
        "asset_kinds": sorted(set(__import__(
            "mmd_mcp.asset_manager.indexer", fromlist=["ASSET_EXTENSIONS"]
        ).ASSET_EXTENSIONS.values())),
    }

    if category:
        key = category.strip().lower()
        if key not in caps:
            return {"ok": False, "error": f"unknown category {category!r}",
                    "available": sorted(caps)}
        return {"ok": True, "category": key, "values": caps[key]}

    return {"ok": True, "capabilities": caps, "counts": {k: len(v) for k, v in caps.items()}}


# ---------------------------------------------------------------------------
# Approval tools
# ---------------------------------------------------------------------------


def request_approval(action: str, summary: str, **details: Any) -> dict:
    """Pre-request approval for an action before calling the gated tool.

    Usually unnecessary -- just call the tool and it will hand you a token
    request.  This exists for clients that prefer to prompt up front.
    """

    manager = get_approval_manager()
    if not manager.requires(action):
        return {"ok": True, "approval_required": False,
                "note": f"action {action!r} is not gated in this configuration"}
    req = manager.request(action, summary, **details)
    return {"ok": True, **req.to_payload()}


def approve_action(approval_token: str) -> dict:
    """Record the **user's** approval for a pending token.

    Only ever call this after the human has actually said yes.  Auto-approving
    on the user's behalf defeats the entire safety design.
    """

    try:
        req = get_approval_manager().approve(approval_token)
    except (SecurityError, KeyError, ValueError) as exc:
        # SecurityError is what ApprovalManager.approve actually raises for an
        # unknown or expired token, and it subclasses PermissionError -- so
        # without it listed here a mistyped token escaped this meta tool as an
        # unhandled exception instead of the documented {"ok": false} envelope.
        return {"ok": False, "error": str(exc),
                "hint": "Tokens are single-use and expire. Re-call the tool to get a fresh one."}
    return {
        "ok": True,
        "approved": True,
        "action": req.action,
        "summary": req.summary,
        "next_step": f"Re-call the original tool with approval_token='{approval_token}'.",
    }


def reject_action(approval_token: str) -> dict:
    """Record the user's refusal and discard the token.

    Reports whether a pending request was actually found.  A silent success for
    an unknown token would be dangerous: if the token is mistyped while relaying
    a user's "no", the original request stays pending and approvable, and the
    refusal is lost with nothing anywhere to say so.
    """

    manager = get_approval_manager()
    known = any(req.token == approval_token for req in manager.pending())
    manager.reject(approval_token)
    if not known:
        return {
            "ok": False,
            "approved": False,
            "token": approval_token,
            "error": f"No pending approval matches token {approval_token!r}",
            "hint": (
                "Nothing was rejected -- the token may be mistyped, already used, or "
                "expired. Call list_pending_approvals() to see what is actually "
                "awaiting a decision. If the user refused an action, make sure the "
                "corresponding request is gone before continuing."
            ),
            "pending": [req.token for req in manager.pending()],
        }
    return {"ok": True, "approved": False, "token": approval_token}


def list_pending_approvals() -> dict:
    """Approvals still awaiting a decision."""

    pending = get_approval_manager().pending()
    return {"ok": True, "count": len(pending), "pending": [p.to_payload() for p in pending]}


def server_info() -> dict:
    """Server version, config source, workspace roots and platform support."""

    from . import __version__
    from .plugins import get_registry
    from .security import readable_roots, writable_roots
    from .win32_gui import is_supported

    cfg = get_config()
    try:
        import mcp  # noqa: F401

        sdk = getattr(mcp, "__version__", "installed")
    except ImportError:
        sdk = None

    return {
        "ok": True,
        "name": SERVER_NAME,
        "version": __version__,
        # `source_path`, not `source` -- Config is a slots dataclass, so the old
        # getattr default matched nothing and this always reported "defaults",
        # hiding which config the server had actually loaded.
        "config_source": str(cfg.source_path) if cfg.source_path else "defaults",
        "mcp_sdk": sdk,
        "workspace": {
            "writable_roots": [str(p) for p in writable_roots(cfg)],
            "readable_roots": [str(p) for p in readable_roots(cfg)],
        },
        "approval_enabled": cfg.approval.enabled,
        "windows_automation": is_supported(),
        "plugins": get_registry().summary()["plugin_count"],
        "tool_count": len(_all_tools()),
    }


# ---------------------------------------------------------------------------
# Server construction
# ---------------------------------------------------------------------------


META_TOOLS: dict[str, Callable[..., Any]] = {
    "get_mmd_guidelines": get_mmd_guidelines,
    "list_capabilities": list_capabilities,
    "request_approval": request_approval,
    "approve_action": approve_action,
    "reject_action": reject_action,
    "list_pending_approvals": list_pending_approvals,
    "server_info": server_info,
}


def _all_tools() -> dict[str, Callable[..., Any]]:
    from .mcp_tools import ALL_TOOLS

    tools: dict[str, Callable[..., Any]] = {**META_TOOLS, **ALL_TOOLS}

    # Plugin tools last so a collision with a core tool is visible rather than
    # silently shadowing it.
    try:
        from .plugins import get_registry

        for pt in get_registry().all_tools():
            if pt.name in tools:
                continue
            tools[pt.name] = pt.func
    except Exception:  # noqa: BLE001
        pass
    return tools


def _require_sdk() -> Any:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "The MCP SDK is not installed.\n\n"
            "  pip install 'mmd-mcp-server[mcp]'\n\n"
            "Everything except the server transport works without it, so the parser, "
            "motion, camera, lighting and audio tools remain usable as a plain library."
        ) from exc
    return FastMCP


def build_server(config: Config | None = None) -> Any:
    """Create the FastMCP server with every tool registered.

    Progress notifications are wired here: the tool layer calls
    ``_common.progress()``, which we forward to the live MCP session so the user
    sees "VMD計算中 40%" rather than an unexplained pause.
    """

    FastMCP = _require_sdk()
    cfg = config or get_config()
    cfg.ensure_directories()

    from .mcp_tools import set_progress_sink
    from .plugins import load_plugins

    load_plugins(cfg)

    server = FastMCP(SERVER_NAME, instructions=SERVER_INSTRUCTIONS)

    def sink(stage: str, fraction: float, message: str) -> None:
        try:
            ctx = server.get_context()
            if ctx is None:
                return
            coro = ctx.report_progress(
                progress=fraction, total=1.0, message=f"{stage} {int(fraction * 100)}% {message}".strip()
            )
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            loop.create_task(coro)
        except Exception:  # noqa: BLE001 - notifications are best effort
            pass

    set_progress_sink(sink)

    for name, func in _all_tools().items():
        server.add_tool(func, name=name, description=(func.__doc__ or "").strip())

    return server


def run_stdio(config: Config | None = None) -> None:
    """Serve over stdio -- the transport Claude Desktop, Cursor and friends use."""

    build_server(config).run(transport="stdio")


def run_sse(config: Config | None = None, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Serve over SSE for HTTP clients."""

    server = build_server(config)
    server.settings.host = host
    server.settings.port = port
    server.run(transport="sse")


def main(argv: list[str] | None = None) -> int:
    """``python -m mmd_mcp.main`` -- stdio unless told otherwise."""

    args = list(sys.argv[1:] if argv is None else argv)

    if "--list-tools" in args:
        tools = _all_tools()
        print(json.dumps(
            {"count": len(tools), "tools": sorted(tools)}, indent=2, ensure_ascii=False
        ))
        return 0

    transport = "stdio"
    if "--transport" in args:
        transport = args[args.index("--transport") + 1]
    elif "--sse" in args:
        transport = "sse"

    if transport == "sse":
        host, port = "127.0.0.1", 8765
        if "--host" in args:
            host = args[args.index("--host") + 1]
        if "--port" in args:
            port = int(args[args.index("--port") + 1])
        run_sse(host=host, port=port)
    else:
        run_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
