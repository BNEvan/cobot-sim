"""Map left-first robot actions to the sixteen physical joint drives."""
import numpy as np

JOINT_NAMES = tuple(f"{side}_joint{i}" for side in ("fl", "fr") for i in range(1, 9))


def command(values, previous, limits, rotation_step=.01, gripper_step=.2):
    requested = np.asarray(values, dtype=np.float32)
    previous = np.asarray(previous, dtype=np.float32)
    if requested.shape != (14,) or previous.shape != (14,):
        raise ValueError("Control vectors must each have 14 entries")
    if not np.isfinite(requested).all() or not np.isfinite(previous).all():
        raise ValueError("Control vectors must be finite")
    if not np.isfinite([rotation_step, gripper_step]).all() or min(rotation_step, gripper_step) <= 0:
        raise ValueError("Step limits must be positive and finite")
    step = np.asarray(([rotation_step] * 6 + [gripper_step]) * 2)
    lower, upper = np.asarray(limits)
    return np.clip(previous + np.clip(requested - previous, -step, step), lower, upper).astype(np.float32)


def physical_targets(values):
    arms = np.asarray(values).reshape(2, 7)
    target = np.empty((2, 8), dtype=arms.dtype)
    target[:, :6] = arms[:, :6]
    half_gap = np.clip(arms[:, 6], 0., .08) * .5
    target[:, 6] = half_gap
    target[:, 7] = -half_gap
    return target.reshape(16)


def robot_state(joint_positions):
    physical = np.asarray(joint_positions).reshape(2, 8)
    arms = np.empty((2, 7), dtype=physical.dtype)
    arms[:, :6] = physical[:, :6]
    arms[:, 6] = physical[:, 6] - physical[:, 7]
    return arms.reshape(14)
