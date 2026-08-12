"""Screenshot-based quality evaluation: pose estimation + framing checks.

The design calls for a *hybrid* loop:

* **numeric** (this module) -- MediaPipe/OpenPose landmarks give objective,
  repeatable measurements: is a limb cut off by the frame edge? is the skeleton
  broken? is the subject centred? is the image too dark?
* **semantic** (the LLM) -- composition, mood, "does this look good?". We hand
  the screenshot plus these numbers to a Vision LLM and let it judge.

Numbers first means the LLM is not asked to eyeball things a measurement can
answer, and the auto-tune loop has a hard convergence criterion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

# MediaPipe Pose landmark indices we care about.
LANDMARK_NAMES: dict[int, str] = {
    0: "nose", 2: "left_eye", 5: "right_eye", 7: "left_ear", 8: "right_ear",
    11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist", 23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee", 27: "left_ankle", 28: "right_ankle",
    31: "left_foot", 32: "right_foot",
}

#: Landmarks that must be inside the frame for a standard full-body shot.
FULL_BODY_REQUIRED = ("nose", "left_shoulder", "right_shoulder", "left_hip",
                      "right_hip", "left_ankle", "right_ankle")


@dataclass(slots=True)
class Landmark:
    name: str
    x: float          # normalized 0..1 (left..right)
    y: float          # normalized 0..1 (top..bottom)
    z: float = 0.0
    visibility: float = 0.0

    @property
    def in_frame(self) -> bool:
        return 0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "visibility": round(self.visibility, 3),
            "in_frame": self.in_frame,
        }


@dataclass(slots=True)
class PoseEvaluation:
    """Objective, numeric verdict on one rendered frame."""

    image_path: str
    detected: bool = False
    #: True once the image was actually opened and its luma measured.  Without
    #: this, an unreadable image is indistinguishable from a pitch-black one,
    #: because both leave ``brightness`` at its 0.0 default.
    image_read: bool = False
    landmarks: dict[str, Landmark] = field(default_factory=dict)
    cropped_parts: list[str] = field(default_factory=list)
    subject_bbox: tuple[float, float, float, float] | None = None
    headroom: float = 0.0
    centering_offset: float = 0.0
    fill_ratio: float = 0.0
    brightness: float = 0.0
    issues: list[str] = field(default_factory=list)
    score: float = 0.0
    backend: str = "none"

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "backend": self.backend,
            "pose_detected": self.detected,
            "score": round(self.score, 3),
            "cropped_parts": self.cropped_parts,
            "subject_bbox": (
                [round(v, 4) for v in self.subject_bbox] if self.subject_bbox else None
            ),
            "headroom": round(self.headroom, 4),
            "centering_offset": round(self.centering_offset, 4),
            "fill_ratio": round(self.fill_ratio, 4),
            "brightness": round(self.brightness, 3) if self.image_read else None,
            "brightness_measured": self.image_read,
            "issues": self.issues,
            "landmarks": {k: v.to_dict() for k, v in self.landmarks.items()},
        }

    def suggestions(self) -> list[dict[str, Any]]:
        """Concrete camera tweaks the auto-tune loop can apply.

        Returns nothing when no pose was detected.  Every check below reads a
        metric that is only populated once landmarks exist, and the dataclass
        defaults all sit inside the "there is a problem" side of their
        thresholds (``headroom == 0.0`` looks like a head against the top edge,
        ``fill_ratio == 0.0`` looks like a subject too small).  Without this
        guard, evaluating a *missing file* yields confident advice to pan and
        zoom -- and the auto-tune loop of spec 4.5 would act on it.
        """
        if not self.detected:
            return []

        out: list[dict[str, Any]] = []
        if self.cropped_parts:
            out.append({
                "action": "zoom_out",
                "amount": 0.18 if len(self.cropped_parts) > 2 else 0.1,
                "reason": f"These body parts are cut off: {', '.join(self.cropped_parts)}",
            })
        if abs(self.centering_offset) > 0.12:
            out.append({
                "action": "pan_x",
                "amount": -self.centering_offset * 0.8,
                "reason": f"Subject is off-centre by {self.centering_offset:+.2f} of the frame width",
            })
        if self.headroom > 0.28:
            out.append({
                "action": "pan_y",
                "amount": -(self.headroom - 0.15),
                "reason": f"Too much empty headroom ({self.headroom:.2f})",
            })
        elif 0.0 <= self.headroom < 0.03 and "head_cropped" not in self.cropped_parts:
            out.append({
                "action": "pan_y",
                "amount": 0.06,
                "reason": "The head is almost touching the top edge",
            })
        if self.fill_ratio < 0.25:
            out.append({
                "action": "zoom_in",
                "amount": 0.15,
                "reason": f"Subject only fills {self.fill_ratio:.0%} of the frame",
            })
        # Only advise on lighting when the luma was actually measured -- the
        # fallback value is a placeholder, not an observation.
        if self.image_read:
            if self.brightness < 0.18:
                out.append({
                    "action": "increase_light",
                    "amount": 0.2,
                    "reason": f"Scene is very dark (mean luma {self.brightness:.2f})",
                })
            elif self.brightness > 0.85:
                out.append({
                    "action": "decrease_light",
                    "amount": 0.15,
                    "reason": f"Scene is blown out (mean luma {self.brightness:.2f})",
                })
        return out


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

_POSE_BACKEND: Any = None


def set_pose_backend(backend: Any) -> None:
    """Inject a fake pose estimator (used in tests)."""
    global _POSE_BACKEND
    _POSE_BACKEND = backend


def _detect_landmarks_mediapipe(image_path: str) -> tuple[dict[str, Landmark], str]:
    try:
        import cv2  # type: ignore[import-not-found]
        import mediapipe as mp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe/OpenCV are not installed. "
            "Install with: pip install 'mmd-mcp-server[vision]'"
        ) from exc

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2) as pose:
        result = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if not result.pose_landmarks:
        return {}, "mediapipe"

    out: dict[str, Landmark] = {}
    for idx, name in LANDMARK_NAMES.items():
        lm = result.pose_landmarks.landmark[idx]
        out[name] = Landmark(
            name=name, x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility
        )
    return out, "mediapipe"


def _image_brightness(image_path: str) -> tuple[float, bool]:
    """Mean luma 0..1 plus whether it was really measured.

    The flag matters: on the fallback paths (no Pillow, undecodable file) the
    returned 0.5 is a placeholder, not a measurement, and a caller that treats
    it as one would report confident lighting advice about an image it never
    managed to open.
    """
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(image_path) as img:
            gray = img.convert("L")
            # Downscale before averaging: a 1920x1080 frame is 2M pixels and the
            # mean luma is identical at thumbnail size, so this turns a
            # noticeable per-frame cost into a negligible one when the vision
            # loop sweeps a whole shot.
            gray.thumbnail((128, 128))
            histogram = gray.histogram()
        total = sum(histogram)
        if not total:
            return 0.5, False
        weighted = sum(level * count for level, count in enumerate(histogram))
        return (weighted / total) / 255.0, True
    except ImportError:
        return 0.5, False
    except Exception:
        return 0.5, False


def evaluate_pose(
    image_path: str,
    *,
    backend: str = "mediapipe",
    shot_type: str = "full_body",
    min_visibility: float = 0.4,
) -> PoseEvaluation:
    """Measure framing/pose quality for one rendered frame."""
    evaluation = PoseEvaluation(image_path=str(image_path))

    if not Path(image_path).exists():
        evaluation.issues.append(f"Image not found: {image_path}")
        return evaluation

    evaluation.brightness, evaluation.image_read = _image_brightness(image_path)

    try:
        if _POSE_BACKEND is not None:
            landmarks, used = _POSE_BACKEND(image_path)
        elif backend == "none":
            landmarks, used = {}, "none"
        else:
            landmarks, used = _detect_landmarks_mediapipe(image_path)
    except (RuntimeError, FileNotFoundError) as exc:
        evaluation.issues.append(str(exc))
        return evaluation

    evaluation.backend = used
    evaluation.landmarks = landmarks
    evaluation.detected = bool(landmarks)

    if not landmarks:
        evaluation.issues.append(
            "No pose detected. The model may be off-screen, extremely small, "
            "or hidden behind an effect."
        )
        return evaluation

    visible = [lm for lm in landmarks.values() if lm.visibility >= min_visibility]
    if not visible:
        evaluation.issues.append("Pose landmarks were found but all have low confidence.")
        return evaluation

    xs = [lm.x for lm in visible]
    ys = [lm.y for lm in visible]
    evaluation.subject_bbox = (min(xs), min(ys), max(xs), max(ys))

    # -- cropping
    required = FULL_BODY_REQUIRED if shot_type == "full_body" else ("nose", "left_shoulder",
                                                                   "right_shoulder")
    for name in required:
        lm = landmarks.get(name)
        if lm is None or lm.visibility < min_visibility:
            evaluation.cropped_parts.append(f"{name}_missing")
        elif not lm.in_frame:
            evaluation.cropped_parts.append(name)

    head = landmarks.get("nose")
    if head is not None and head.y < 0.0:
        evaluation.cropped_parts.append("head_cropped")

    # -- framing metrics
    x0, y0, x1, y1 = evaluation.subject_bbox
    subject_center_x = (x0 + x1) * 0.5
    evaluation.centering_offset = subject_center_x - 0.5
    evaluation.headroom = max(0.0, y0)
    evaluation.fill_ratio = max(0.0, (x1 - x0)) * max(0.0, (y1 - y0))

    # -- skeleton sanity (a "broken" pose has impossible proportions)
    ls, rs = landmarks.get("left_shoulder"), landmarks.get("right_shoulder")
    lh, rh = landmarks.get("left_hip"), landmarks.get("right_hip")
    if ls and rs and lh and rh:
        shoulder_w = abs(ls.x - rs.x)
        hip_w = abs(lh.x - rh.x)
        torso_h = abs(((ls.y + rs.y) / 2) - ((lh.y + rh.y) / 2))
        if torso_h > 1e-4 and shoulder_w / torso_h > 4.0:
            evaluation.issues.append(
                "Torso looks squashed (shoulder width vs torso height is extreme) -- "
                "possible broken pose or extreme camera angle."
            )
        if hip_w > 1e-4 and shoulder_w / hip_w > 4.0:
            evaluation.issues.append("Shoulder/hip ratio is anatomically implausible.")

    # -- score
    score = 1.0
    score -= 0.15 * len(evaluation.cropped_parts)
    score -= 0.5 * max(0.0, abs(evaluation.centering_offset) - 0.1)
    score -= 0.3 * max(0.0, 0.25 - evaluation.fill_ratio)
    score -= 0.3 * max(0.0, evaluation.headroom - 0.3)
    if evaluation.image_read and (evaluation.brightness < 0.15 or evaluation.brightness > 0.9):
        score -= 0.2
    score -= 0.1 * len(evaluation.issues)
    evaluation.score = max(0.0, min(1.0, score))

    if evaluation.cropped_parts:
        evaluation.issues.append(
            f"Framing cuts off: {', '.join(sorted(set(evaluation.cropped_parts)))}"
        )

    return evaluation


def build_vision_llm_prompt(evaluation: PoseEvaluation, intent: str = "") -> str:
    """Compose the question we hand to the Vision LLM alongside the screenshot.

    Numeric findings are stated up front so the LLM spends its judgement on the
    subjective half of the problem.
    """
    facts = [
        f"- pose detected: {evaluation.detected} (backend: {evaluation.backend})",
        f"- objective framing score: {evaluation.score:.2f}/1.00",
        f"- subject fills {evaluation.fill_ratio:.0%} of the frame",
        f"- horizontal centering offset: {evaluation.centering_offset:+.2f}",
        f"- headroom: {evaluation.headroom:.2f}",
        (
            f"- mean brightness: {evaluation.brightness:.2f}"
            if evaluation.image_read
            else "- mean brightness: NOT MEASURED (judge the lighting yourself)"
        ),
    ]
    if evaluation.cropped_parts:
        facts.append(f"- CUT OFF by the frame: {', '.join(sorted(set(evaluation.cropped_parts)))}")
    if evaluation.issues:
        facts.append(f"- detected issues: {'; '.join(evaluation.issues)}")

    intent_line = f'The director\'s intent for this shot is: "{intent}"\n' if intent else ""

    return (
        "You are reviewing a single frame rendered in MikuMikuDance.\n\n"
        f"{intent_line}"
        "A pose estimator has already measured the objective properties:\n"
        + "\n".join(facts)
        + "\n\nDo not re-measure those numbers. Instead judge what they cannot capture:\n"
        "1. Composition and visual balance (rule of thirds, negative space, lines).\n"
        "2. Whether the character's expression and body language match the intent.\n"
        "3. Lighting mood, colour and readability of the silhouette.\n"
        "4. Anything that looks broken or unnatural to a human eye.\n\n"
        "Reply as JSON:\n"
        '{"verdict": "good|acceptable|needs_work", "reasons": [...], '
        '"camera_adjustments": [{"action": "...", "amount": 0.0, "reason": "..."}], '
        '"expression_adjustments": [...]}'
    )


def merge_feedback(
    evaluation: PoseEvaluation,
    llm_response: dict | None = None,
) -> dict:
    """Combine numeric suggestions with the Vision LLM's, numeric taking priority."""
    numeric = evaluation.suggestions()
    llm_adjustments = list((llm_response or {}).get("camera_adjustments", []))

    # Objective fixes (cropping etc.) win: never let a subjective note override
    # a measurably cut-off limb.
    numeric_actions = {a["action"] for a in numeric}
    merged = numeric + [a for a in llm_adjustments if a.get("action") not in numeric_actions]

    verdict = (llm_response or {}).get("verdict")
    if evaluation.cropped_parts:
        verdict = "needs_work"
    elif verdict is None:
        verdict = "good" if evaluation.score >= 0.8 else (
            "acceptable" if evaluation.score >= 0.55 else "needs_work"
        )

    return {
        "verdict": verdict,
        "objective_score": round(evaluation.score, 3),
        "adjustments": merged,
        "numeric_issues": evaluation.issues,
        "llm_reasons": (llm_response or {}).get("reasons", []),
        "converged": verdict == "good" and not merged,
    }


def evaluate_sequence(
    image_paths: Sequence[str],
    *,
    backend: str = "mediapipe",
    shot_type: str = "full_body",
) -> dict:
    """Evaluate several frames and report the worst offenders."""
    evaluations = [
        evaluate_pose(p, backend=backend, shot_type=shot_type) for p in image_paths
    ]
    scored = [e for e in evaluations if e.detected]
    return {
        "frame_count": len(evaluations),
        "detected_count": len(scored),
        "mean_score": (
            round(sum(e.score for e in scored) / len(scored), 3) if scored else 0.0
        ),
        "worst_frames": [
            e.to_dict() for e in sorted(scored, key=lambda e: e.score)[:3]
        ],
        "all_issues": sorted({i for e in evaluations for i in e.issues}),
    }
