"""Inverse kinematics for foot / hand / fingertip targeting.

Two solvers are provided:

* :func:`solve_ccd` -- Cyclic Coordinate Descent. General purpose, handles
  chains of any length, respects per-joint angle limits. This mirrors what
  MMD's own IK does internally.
* :func:`solve_two_bone` -- closed-form analytic solve for the 2-bone case
  (thigh/shin, upper-arm/forearm). Exact, zero iterations, and it always picks
  a sane knee/elbow bend direction via an explicit pole vector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from . import math_3d as m3
from .math_3d import Quat, Vec3


@dataclass(slots=True)
class IKJoint:
    """One link in an IK chain."""

    name: str
    #: Rest position in model space.
    position: Vec3
    #: Current local rotation.
    rotation: Quat = (0.0, 0.0, 0.0, 1.0)
    #: Optional Euler limits in degrees, ``(min, max)`` per axis.
    limit_min: Vec3 | None = None
    limit_max: Vec3 | None = None

    def clamp_rotation(self, q: Quat) -> Quat:
        if self.limit_min is None and self.limit_max is None:
            return q
        ex, ey, ez = m3.quat_to_euler(q)
        lo = self.limit_min or (-360.0, -360.0, -360.0)
        hi = self.limit_max or (360.0, 360.0, 360.0)
        return m3.quat_from_euler(
            m3.clamp(ex, lo[0], hi[0]),
            m3.clamp(ey, lo[1], hi[1]),
            m3.clamp(ez, lo[2], hi[2]),
        )


@dataclass(slots=True)
class IKResult:
    """Outcome of an IK solve."""

    rotations: dict[str, Quat] = field(default_factory=dict)
    positions: dict[str, Vec3] = field(default_factory=dict)
    end_effector: Vec3 = (0.0, 0.0, 0.0)
    error: float = 0.0
    iterations: int = 0
    converged: bool = False
    reachable: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "rotations": {k: [round(c, 6) for c in v] for k, v in self.rotations.items()},
            "end_effector": [round(c, 5) for c in self.end_effector],
            "error": round(self.error, 6),
            "iterations": self.iterations,
            "converged": self.converged,
            "reachable": self.reachable,
            "notes": self.notes,
        }


#: Anatomically sane joint limits for the standard MMD skeleton (degrees).
DEFAULT_JOINT_LIMITS: dict[str, tuple[Vec3, Vec3]] = {
    # Knees only bend forward (negative X in MMD's convention).
    "左ひざ": ((-180.0, 0.0, 0.0), (-0.5, 0.0, 0.0)),
    "右ひざ": ((-180.0, 0.0, 0.0), (-0.5, 0.0, 0.0)),
    # Elbows: hinge with a little twist.
    "左ひじ": ((-10.0, -160.0, -10.0), (10.0, 0.0, 10.0)),
    "右ひじ": ((-10.0, 0.0, -10.0), (10.0, 160.0, 10.0)),
    # Hips: wide but not absurd.
    "左足": ((-130.0, -60.0, -60.0), (60.0, 60.0, 60.0)),
    "右足": ((-130.0, -60.0, -60.0), (60.0, 60.0, 60.0)),
    "左足首": ((-45.0, -30.0, -30.0), (45.0, 30.0, 30.0)),
    "右足首": ((-45.0, -30.0, -30.0), (45.0, 30.0, 30.0)),
    "首": ((-45.0, -60.0, -30.0), (45.0, 60.0, 30.0)),
    "頭": ((-40.0, -70.0, -35.0), (40.0, 70.0, 35.0)),
}


def joint_limits_for(name: str) -> tuple[Vec3 | None, Vec3 | None]:
    limits = DEFAULT_JOINT_LIMITS.get(name)
    if limits is None:
        return None, None
    return limits


def build_chain(
    bone_positions: Sequence[tuple[str, Vec3]],
    *,
    apply_default_limits: bool = True,
) -> list[IKJoint]:
    """Build an :class:`IKJoint` chain from ``(name, position)`` pairs.

    The chain runs root-first; the last entry is the end effector.
    """
    chain: list[IKJoint] = []
    for name, pos in bone_positions:
        lo, hi = joint_limits_for(name) if apply_default_limits else (None, None)
        chain.append(IKJoint(name=name, position=m3.vec3(pos), limit_min=lo, limit_max=hi))
    return chain


def chain_reach(chain: Sequence[IKJoint]) -> float:
    """Maximum distance the end effector can travel from the chain root."""
    return sum(
        m3.vec_distance(chain[i].position, chain[i + 1].position)
        for i in range(len(chain) - 1)
    )


def solve_ccd(
    chain: Sequence[IKJoint],
    target: Vec3,
    *,
    max_iterations: int = 32,
    tolerance: float = 1e-3,
    max_step_deg: float = 20.0,
    apply_limits: bool = True,
) -> IKResult:
    """Cyclic Coordinate Descent IK.

    The chain is ``[root, ..., end_effector]``. Only the joints *before* the
    end effector rotate. ``max_step_deg`` throttles per-iteration rotation,
    which is what keeps the result smooth instead of snapping (MMD itself uses
    the ``ik_limit_radian`` field for the same purpose).
    """
    if len(chain) < 2:
        raise ValueError("An IK chain needs at least 2 joints (one link).")

    result = IKResult()
    positions: list[Vec3] = [m3.vec3(j.position) for j in chain]
    rotations: list[Quat] = [m3.IDENTITY_QUAT for _ in chain]
    target = m3.vec3(target)

    reach = chain_reach(chain)
    root_to_target = m3.vec_distance(positions[0], target)
    if root_to_target > reach + 1e-6:
        result.reachable = False
        result.notes.append(
            f"Target is {root_to_target:.3f} away but the chain only reaches "
            f"{reach:.3f}; solving for the closest achievable pose "
            f"(the limb will be fully extended)."
        )

    end = len(chain) - 1
    for iteration in range(1, max_iterations + 1):
        result.iterations = iteration
        error = m3.vec_distance(positions[end], target)
        if error < tolerance:
            result.converged = True
            break

        for i in range(end - 1, -1, -1):
            to_end = m3.vec_sub(positions[end], positions[i])
            to_target = m3.vec_sub(target, positions[i])
            if m3.vec_length(to_end) < 1e-6 or m3.vec_length(to_target) < 1e-6:
                continue

            u = m3.vec_normalize(to_end)
            v = m3.vec_normalize(to_target)
            dot = m3.clamp(m3.vec_dot(u, v), -1.0, 1.0)
            angle = math.degrees(math.acos(dot))
            if angle < 1e-4:
                continue
            angle = min(angle, max_step_deg)

            axis = m3.vec_cross(u, v)
            if m3.vec_length(axis) < 1e-8:
                continue
            delta = m3.quat_from_axis_angle(axis, angle)

            candidate = m3.quat_multiply(delta, rotations[i])
            if apply_limits:
                candidate = chain[i].clamp_rotation(candidate)
                # Recompute the effective delta after clamping.
                delta = m3.quat_multiply(candidate, m3.quat_conjugate(rotations[i]))
            rotations[i] = m3.quat_normalize(candidate)

            # Rigid-rotate the downstream sub-chain around joint i.
            pivot = positions[i]
            for j in range(i + 1, len(chain)):
                offset = m3.vec_sub(positions[j], pivot)
                positions[j] = m3.vec_add(pivot, m3.quat_rotate_vector(delta, offset))

    result.error = m3.vec_distance(positions[end], target)
    result.converged = result.converged or result.error < tolerance
    result.end_effector = positions[end]
    result.rotations = {chain[i].name: rotations[i] for i in range(end)}
    result.positions = {chain[i].name: positions[i] for i in range(len(chain))}
    return result


def solve_two_bone(
    root: Vec3,
    mid: Vec3,
    end: Vec3,
    target: Vec3,
    pole: Vec3 | None = None,
    *,
    root_name: str = "root",
    mid_name: str = "mid",
) -> IKResult:
    """Analytic 2-bone IK (law of cosines) -- the go-to solver for legs/arms.

    *pole* controls which way the knee/elbow points. When omitted we reuse the
    current bend plane, which keeps the existing pose's character.
    """
    root, mid, end, target = (m3.vec3(v) for v in (root, mid, end, target))
    result = IKResult()

    len_upper = m3.vec_distance(root, mid)
    len_lower = m3.vec_distance(mid, end)
    total = len_upper + len_lower

    to_target = m3.vec_sub(target, root)
    dist = m3.vec_length(to_target)

    if dist < 1e-6:
        result.notes.append("Target coincides with the chain root; pose unchanged.")
        result.end_effector = end
        result.rotations = {root_name: m3.IDENTITY_QUAT, mid_name: m3.IDENTITY_QUAT}
        return result

    clamped = min(dist, total - 1e-4)
    if dist > total:
        result.reachable = False
        result.notes.append(
            f"Target {dist:.3f} exceeds limb length {total:.3f}; extending fully."
        )

    dir_target = m3.vec_normalize(to_target)

    # Bend plane: prefer the caller's pole, else keep the current one.
    if pole is not None:
        bend_hint = m3.vec_sub(m3.vec3(pole), root)
    else:
        bend_hint = m3.vec_sub(mid, root)
    perp = m3.vec_sub(bend_hint, m3.vec_scale(dir_target, m3.vec_dot(bend_hint, dir_target)))
    if m3.vec_length(perp) < 1e-6:
        # Degenerate (already straight): pick any consistent perpendicular.
        fallback = (0.0, 0.0, 1.0) if abs(dir_target[1]) < 0.9 else (1.0, 0.0, 0.0)
        perp = m3.vec_cross(dir_target, fallback)
    perp = m3.vec_normalize(perp)

    # Law of cosines for the root joint's opening angle.
    cos_root = (len_upper**2 + clamped**2 - len_lower**2) / (2.0 * len_upper * clamped)
    angle_root = math.acos(m3.clamp(cos_root, -1.0, 1.0))

    new_mid = m3.vec_add(
        root,
        m3.vec_add(
            m3.vec_scale(dir_target, len_upper * math.cos(angle_root)),
            m3.vec_scale(perp, len_upper * math.sin(angle_root)),
        ),
    )
    new_end = m3.vec_add(root, m3.vec_scale(dir_target, clamped))

    rot_root = _rotation_between(m3.vec_sub(mid, root), m3.vec_sub(new_mid, root))
    old_lower = m3.vec_sub(end, mid)
    new_lower = m3.vec_sub(new_end, new_mid)
    rot_mid_world = _rotation_between(old_lower, new_lower)
    # Express the mid rotation locally (i.e. after the root already rotated).
    rot_mid = m3.quat_multiply(m3.quat_conjugate(rot_root), rot_mid_world)

    result.rotations = {root_name: rot_root, mid_name: rot_mid}
    result.positions = {root_name: root, mid_name: new_mid, "end": new_end}
    result.end_effector = new_end
    result.error = m3.vec_distance(new_end, target)
    result.converged = result.error < 1e-3
    result.iterations = 1
    return result


def _rotation_between(a: Vec3, b: Vec3) -> Quat:
    """Shortest rotation taking direction *a* onto direction *b*."""
    u = m3.vec_normalize(a)
    v = m3.vec_normalize(b)
    if m3.vec_length(u) < 1e-8 or m3.vec_length(v) < 1e-8:
        return m3.IDENTITY_QUAT
    dot = m3.clamp(m3.vec_dot(u, v), -1.0, 1.0)
    if dot > 0.999999:
        return m3.IDENTITY_QUAT
    if dot < -0.999999:  # 180-degree flip: any perpendicular axis works
        fallback = (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0)
        axis = m3.vec_normalize(m3.vec_cross(u, fallback))
        return m3.quat_from_axis_angle(axis, 180.0)
    axis = m3.vec_cross(u, v)
    return m3.quat_from_axis_angle(axis, math.degrees(math.acos(dot)))


# ---------------------------------------------------------------------------
# Gaze IK -- the 70/20/10 eye/head/neck distribution from the design doc
# ---------------------------------------------------------------------------

GAZE_DISTRIBUTION: dict[str, float] = {"両目": 0.70, "頭": 0.20, "首": 0.10}


def solve_gaze(
    eye_position: Vec3,
    target: Vec3,
    *,
    forward: Vec3 = (0.0, 0.0, 1.0),
    distribution: dict[str, float] | None = None,
    max_eye_deg: float = 25.0,
    max_head_deg: float = 45.0,
    max_neck_deg: float = 30.0,
) -> dict[str, Quat]:
    """Distribute a look-at rotation across eyes, head and neck.

    Splitting the rotation this way is what makes a gaze read as *natural*
    rather than an owl-like head snap: the eyes lead, the head follows, the
    neck contributes the least.
    """
    dist = distribution or GAZE_DISTRIBUTION
    direction = m3.vec_sub(m3.vec3(target), m3.vec3(eye_position))
    if m3.vec_length(direction) < 1e-6:
        return {name: m3.IDENTITY_QUAT for name in dist}

    full = _rotation_between(forward, direction)
    caps = {"両目": max_eye_deg, "頭": max_head_deg, "首": max_neck_deg}

    out: dict[str, Quat] = {}
    for bone, share in dist.items():
        partial = m3.quat_scale_angle(full, share)
        cap = caps.get(bone)
        if cap is not None:
            axis, angle = m3.quat_to_axis_angle(partial)
            if angle > cap:
                partial = m3.quat_from_axis_angle(axis, cap)
        out[bone] = partial
    return out


def foot_ik_targets_from_ground(
    ankle_positions: dict[str, Vec3],
    ground_y: float = 0.0,
    *,
    ankle_height: float = 1.2,
) -> dict[str, Vec3]:
    """Snap foot IK targets to the ground plane, preventing floor penetration."""
    out: dict[str, Vec3] = {}
    for name, pos in ankle_positions.items():
        x, y, z = m3.vec3(pos)
        out[name] = (x, max(y, ground_y + ankle_height), z)
    return out
