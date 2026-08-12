"""Quaternions, Euler angles and Bezier interpolation for MMD.

Conventions used consistently across the whole project:

* Quaternions are ``(x, y, z, w)`` -- the same order VMD stores them in.
* Euler angles are **degrees** at the API surface, radians internally, and the
  rotation order is MMD's **YXZ** (yaw, then pitch, then roll).
* MMD's coordinate system is left-handed, Y-up, +Z into the screen.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]

IDENTITY_QUAT: Quat = (0.0, 0.0, 0.0, 1.0)
EPSILON = 1e-8


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------

def vec3(values: Iterable[float]) -> Vec3:
    x, y, z = (float(v) for v in values)
    return (x, y, z)


def vec_add(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_sub(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_scale(a: Sequence[float], s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def vec_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec_length(a: Sequence[float]) -> float:
    return math.sqrt(vec_dot(a, a))


def vec_normalize(a: Sequence[float]) -> Vec3:
    length = vec_length(a)
    if length < EPSILON:
        return (0.0, 0.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)


def vec_lerp(a: Sequence[float], b: Sequence[float], t: float) -> Vec3:
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def vec_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return vec_length(vec_sub(a, b))


# ---------------------------------------------------------------------------
# Quaternions
# ---------------------------------------------------------------------------

def quat_normalize(q: Sequence[float]) -> Quat:
    n = math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2 + q[3] ** 2)
    if n < EPSILON:
        return IDENTITY_QUAT
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def quat_conjugate(q: Sequence[float]) -> Quat:
    return (-q[0], -q[1], -q[2], q[3])


def quat_multiply(a: Sequence[float], b: Sequence[float]) -> Quat:
    """Hamilton product ``a * b`` -- apply *b* first, then *a*."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


def quat_rotate_vector(q: Sequence[float], v: Sequence[float]) -> Vec3:
    """Rotate *v* by unit quaternion *q* (uses the fast cross-product form)."""
    qx, qy, qz, qw = quat_normalize(q)
    u = (qx, qy, qz)
    uv = vec_cross(u, v)
    uuv = vec_cross(u, uv)
    return (
        v[0] + 2.0 * (qw * uv[0] + uuv[0]),
        v[1] + 2.0 * (qw * uv[1] + uuv[1]),
        v[2] + 2.0 * (qw * uv[2] + uuv[2]),
    )


def quat_from_axis_angle(axis: Sequence[float], angle_deg: float) -> Quat:
    ax, ay, az = vec_normalize(axis)
    half = math.radians(angle_deg) * 0.5
    s = math.sin(half)
    return (ax * s, ay * s, az * s, math.cos(half))


def quat_to_axis_angle(q: Sequence[float]) -> tuple[Vec3, float]:
    x, y, z, w = quat_normalize(q)
    w = max(-1.0, min(1.0, w))
    angle = 2.0 * math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w * w))
    if s < EPSILON:
        return ((1.0, 0.0, 0.0), 0.0)
    return ((x / s, y / s, z / s), math.degrees(angle))


def quat_angle_between(a: Sequence[float], b: Sequence[float]) -> float:
    """Shortest rotation angle between two orientations, in degrees."""
    d = abs(quat_dot(quat_normalize(a), quat_normalize(b)))
    d = max(-1.0, min(1.0, d))
    return math.degrees(2.0 * math.acos(d))


def quat_from_euler(x_deg: float, y_deg: float, z_deg: float) -> Quat:
    """MMD YXZ-order Euler (degrees) -> quaternion."""
    rx = quat_from_axis_angle((1.0, 0.0, 0.0), x_deg)
    ry = quat_from_axis_angle((0.0, 1.0, 0.0), y_deg)
    rz = quat_from_axis_angle((0.0, 0.0, 1.0), z_deg)
    return quat_normalize(quat_multiply(quat_multiply(ry, rx), rz))


def quat_to_euler(q: Sequence[float]) -> Vec3:
    """Quaternion -> MMD YXZ Euler in degrees (gimbal-safe at the poles)."""
    x, y, z, w = quat_normalize(q)

    # sin(pitch) term of the YXZ decomposition.
    sin_x = 2.0 * (w * x - y * z)
    sin_x = max(-1.0, min(1.0, sin_x))
    pitch = math.asin(sin_x)

    if abs(sin_x) > 1.0 - 1e-6:
        # Gimbal lock: roll is degenerate, fold it into yaw.
        yaw = math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (x * x + y * y))
        roll = 0.0
    else:
        yaw = math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (x * x + y * y))
        roll = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (x * x + z * z))

    return (math.degrees(pitch), math.degrees(yaw), math.degrees(roll))


def quat_slerp(a: Sequence[float], b: Sequence[float], t: float) -> Quat:
    """Spherical linear interpolation, always along the short arc."""
    qa = quat_normalize(a)
    qb = quat_normalize(b)
    dot = quat_dot(qa, qb)

    if dot < 0.0:  # take the shorter path
        qb = (-qb[0], -qb[1], -qb[2], -qb[3])
        dot = -dot

    if dot > 0.9995:  # nearly parallel -> plain lerp avoids division blowup
        result = tuple(qa[i] + (qb[i] - qa[i]) * t for i in range(4))
        return quat_normalize(result)

    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta_0 * t
    sin_theta_0 = math.sin(theta_0)
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return quat_normalize(tuple(qa[i] * s0 + qb[i] * s1 for i in range(4)))


def quat_nlerp(a: Sequence[float], b: Sequence[float], t: float) -> Quat:
    """Normalized lerp -- the "simple morphing" fast path from the spec."""
    qa = quat_normalize(a)
    qb = quat_normalize(b)
    if quat_dot(qa, qb) < 0.0:
        qb = (-qb[0], -qb[1], -qb[2], -qb[3])
    return quat_normalize(tuple(qa[i] + (qb[i] - qa[i]) * t for i in range(4)))


def quat_look_rotation(forward: Sequence[float], up: Sequence[float] = (0.0, 1.0, 0.0)) -> Quat:
    """Build the rotation that points +Z along *forward* (MMD's gaze basis)."""
    f = vec_normalize(forward)
    if vec_length(f) < EPSILON:
        return IDENTITY_QUAT
    u = vec_normalize(up)
    if abs(vec_dot(f, u)) > 0.9999:  # forward parallel to up -> pick a new up
        u = (0.0, 0.0, 1.0) if abs(f[1]) > 0.9 else (0.0, 1.0, 0.0)
    right = vec_normalize(vec_cross(u, f))
    new_up = vec_cross(f, right)

    m = np.array(
        [
            [right[0], new_up[0], f[0]],
            [right[1], new_up[1], f[1]],
            [right[2], new_up[2], f[2]],
        ],
        dtype=np.float64,
    )
    return matrix_to_quat(m)


def matrix_to_quat(m: np.ndarray) -> Quat:
    """3x3 rotation matrix -> quaternion (Shepperd's stable branch method)."""
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return quat_normalize((x, y, z, w))


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_swing_twist(q: Sequence[float], axis: Sequence[float]) -> tuple[Quat, Quat]:
    """Decompose *q* into (swing, twist) about *axis*. Used by IK limits."""
    a = vec_normalize(axis)
    proj = vec_dot((q[0], q[1], q[2]), a)
    twist = quat_normalize((a[0] * proj, a[1] * proj, a[2] * proj, q[3]))
    swing = quat_multiply(q, quat_conjugate(twist))
    return quat_normalize(swing), twist


def quat_scale_angle(q: Sequence[float], factor: float) -> Quat:
    """Scale a rotation's magnitude, keeping its axis (gaze distribution)."""
    axis, angle = quat_to_axis_angle(q)
    return quat_from_axis_angle(axis, angle * factor)


# ---------------------------------------------------------------------------
# Bezier interpolation (MMD's 0..127 control-point encoding)
# ---------------------------------------------------------------------------

def bezier_evaluate(x1: float, y1: float, x2: float, y2: float, t: float,
                    iterations: int = 12) -> float:
    """Evaluate a MMD cubic Bezier easing curve at normalized time *t*.

    Control points are given in the 0..127 integer domain that VMD stores
    (P0=(0,0), P3=(127,127) are implicit). Returns the eased 0..1 value.

    Solved with bisection on the x-axis -- 12 iterations gives ~2e-4 accuracy,
    which is finer than a single 1/30 s frame can express.
    """
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0

    px1, py1 = x1 / 127.0, y1 / 127.0
    px2, py2 = x2 / 127.0, y2 / 127.0

    # Linear curve short-circuit (MMD's default 20/20/107/107 is very close).
    if abs(px1 - py1) < 1e-6 and abs(px2 - py2) < 1e-6:
        return t

    def bezier_axis(p1: float, p2: float, s: float) -> float:
        inv = 1.0 - s
        return 3.0 * inv * inv * s * p1 + 3.0 * inv * s * s * p2 + s * s * s

    low, high = 0.0, 1.0
    s = t
    for _ in range(iterations):
        x = bezier_axis(px1, px2, s)
        if abs(x - t) < 1e-6:
            break
        if x < t:
            low = s
        else:
            high = s
        s = (low + high) * 0.5

    return bezier_axis(py1, py2, s)


#: Named easing presets as ``(x1, y1, x2, y2)`` in MMD's 0..127 domain.
EASING_PRESETS: dict[str, tuple[int, int, int, int]] = {
    "linear": (20, 20, 107, 107),
    "ease_in": (64, 0, 107, 107),
    "ease_out": (20, 20, 64, 127),
    "ease_in_out": (64, 0, 64, 127),
    "ease_in_strong": (100, 0, 120, 100),
    "ease_out_strong": (7, 27, 27, 127),
    "smooth": (40, 20, 87, 107),
    "sharp": (10, 30, 117, 97),
    "anticipate": (90, 0, 40, 127),      # slight pull-back before the move
    "overshoot": (20, 40, 30, 127),      # settles past the target then back
    "hold": (127, 0, 127, 0),            # step: stay, then snap
    "snap": (0, 127, 0, 127),            # jump immediately, then hold
}


def easing_preset(name: str) -> tuple[int, int, int, int]:
    key = name.strip().lower().replace("-", "_")
    if key not in EASING_PRESETS:
        raise KeyError(
            f"Unknown easing preset '{name}'. Available: {sorted(EASING_PRESETS)}"
        )
    return EASING_PRESETS[key]


def apply_easing(name: str, t: float) -> float:
    x1, y1, x2, y2 = easing_preset(name)
    return bezier_evaluate(x1, y1, x2, y2, t)


# ---------------------------------------------------------------------------
# Frame-space helpers
# ---------------------------------------------------------------------------

def normalized_time(frame: int, start: int, end: int) -> float:
    if end <= start:
        return 1.0
    return max(0.0, min(1.0, (frame - start) / float(end - start)))


def seconds_to_frames(seconds: float, fps: int = 30) -> int:
    return int(round(seconds * fps))


def frames_to_seconds(frames: int, fps: int = 30) -> float:
    return frames / float(fps)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def smooth_quaternion_series(
    quats: Sequence[Quat], window: int = 3, *, keep_ends: bool = True
) -> list[Quat]:
    """Moving-average smoothing in quaternion space with hemisphere alignment.

    Naive averaging of quaternions flips sign at the antipode and produces the
    exact jitter we are trying to remove, so we align every sample to the
    previous one's hemisphere first.

    ``keep_ends`` (default) leaves the first and last sample untouched. At the
    edges the averaging window is necessarily one-sided, which drags the endpoint
    toward its neighbour -- and the first/last key of a track is almost always
    deliberate: the starting pose, the final pose, or the seam of a loop. Moving
    it by a few degrees turns a clean loop into a visible hitch.
    """
    if window < 2 or len(quats) < 3:
        return [quat_normalize(q) for q in quats]

    aligned: list[Quat] = [quat_normalize(quats[0])]
    for q in quats[1:]:
        qn = quat_normalize(q)
        if quat_dot(aligned[-1], qn) < 0.0:
            qn = (-qn[0], -qn[1], -qn[2], -qn[3])
        aligned.append(qn)

    half = window // 2
    last = len(aligned) - 1
    out: list[Quat] = []
    for i in range(len(aligned)):
        if keep_ends and i in (0, last):
            out.append(aligned[i])
            continue
        lo = max(0, i - half)
        hi = min(len(aligned), i + half + 1)
        acc = [0.0, 0.0, 0.0, 0.0]
        for j in range(lo, hi):
            for k in range(4):
                acc[k] += aligned[j][k]
        out.append(quat_normalize(tuple(acc)))
    return out


def detect_rotation_jumps(quats: Sequence[Quat], threshold_deg: float = 90.0) -> list[int]:
    """Indices where consecutive rotations jump more than *threshold_deg*.

    A large jump between adjacent frames is the signature of a gimbal-lock
    artifact or a bad Euler->quaternion round trip.
    """
    jumps: list[int] = []
    for i in range(1, len(quats)):
        if quat_angle_between(quats[i - 1], quats[i]) > threshold_deg:
            jumps.append(i)
    return jumps
