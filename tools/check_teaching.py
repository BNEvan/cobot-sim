"""Check recorded teaching time, handoffs, and optional Isaac replay alignment."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from cobot_sim.export import dataset_description
from cobot_sim.policy import CAMERAS


def scene_motion(f):
    """Compare spatial averages after warmup to suppress stochastic RTX noise."""
    n = len(f["action"])
    indices = np.linspace(min(25, n // 5), n - 1, 12, dtype=int)
    result = {}
    for name in CAMERAS:
        stream = f["observations/images/" + name]
        h, w = stream.shape[1:3]
        sy, sx = max(h // 30, 1), max(w // 40, 1)
        def tiles(i):
            frame = stream[i][:h // sy * sy, :w // sx * sx]
            return frame.reshape(h // sy, sy, w // sx, sx, 3).mean(axis=(1, 3, 4))
        first = tiles(indices[0])
        result[name] = max(float(np.abs(tiles(i) - first).mean()) for i in indices[1:])
    return result


def check(path, replay=None):
    fps, shape = dataset_description([path], None)
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs["metadata_json"])
        enabled = f["rollout/teleop/enabled"][:].astype(bool)
        times = f["rollout/sample_timestamp"][:]
        wall = f["rollout/teleop/real_timestamp"][:]
        q = f["observations/qpos"][:]
        action = f["action"][:]
        n = len(times)
        if enabled.shape != (n, 2) or not np.allclose(times, np.arange(n) / fps, atol=1e-7, rtol=0):
            raise ValueError("Invalid enable stream or logical clock")
        dt = np.diff(wall)
        active = dt[enabled[1:].any(axis=1) & enabled[:-1].any(axis=1)]
        report = dict(source=str(path), frames=n, device=meta.get("device"), fps=fps,
                      duration_s=n / fps, over_60s=bool(times[-1] > 60),
                      devices=[d["kind"] for d in meta["devices"]], events=meta.get("events", []),
                      max_wall_gap_s=float(dt.max()), both_enabled=int(enabled.all(axis=1).sum()),
                      active_median_fps=float(1 / np.median(active)) if len(active) else None,
                      camera_shape=shape, image_change=scene_motion(f))
        for i, arm in enumerate(("left", "right")):
            j = i * 7
            gap = q[:, j+6] * 1000
            delta = np.abs(np.diff(action[:, j:j+7], axis=0))
            rising = enabled[1:, i] & ~enabled[:-1, i]
            report[arm] = dict(enabled=int(enabled[:, i].sum()), engagements=int(rising.sum()),
                               off_target_changes=int((delta[~enabled[1:, i]].max(axis=1) > 1e-6).sum()),
                               first_step_rad=float(delta[rising, :6].max(initial=0)),
                               gap_command_levels=int(np.unique(np.round(action[enabled[:, i], j+6], 5)).size),
                               gap_mm=[float(gap.min()), float(gap.max())],
                               joint_range_rad=np.ptp(q[:, j:j+6], axis=0).tolist())
            if "rollout/teleop/limit_code" in f:
                codes = f["rollout/teleop/limit_code"][:, i]
                report[arm]["limits"] = [
                    dict(code=int(code), frames=int(count),
                         reason=meta.get("limit_codes", {}).get(str(int(code)), "未知限制"))
                    for code, count in zip(*np.unique(codes, return_counts=True)) if code
                ]
            if "rollout/teleop/input_grip" in f and enabled[:, i].any():
                grip = f["rollout/teleop/input_grip"][:, i][enabled[:, i]]
                report[arm]["trigger_range"] = [float(grip.min()), float(grip.max())]
                report[arm]["trigger_levels"] = int(np.unique(np.round(grip, 4)).size)
            if "rollout/teleop/input_quat_xyzw" in f:
                # Measure wrist input within one clutch at a time. Regripping is free.
                quat = f["rollout/teleop/input_quat_xyzw"][:, i]
                edges = np.flatnonzero(np.diff(np.r_[False, enabled[:, i], False]))
                angles = [2 * np.arccos(np.clip(np.abs(quat[a:b] @ quat[a]), 0, 1)).max()
                          for a, b in edges.reshape(-1, 2)]
                report[arm]["max_input_turn_deg"] = float(np.rad2deg(max(angles, default=0.0)))
    if replay:
        with h5py.File(replay, "r") as other:
            report["replay"] = dict(path=str(replay), frames=len(other["action"]),
                                    image_change=scene_motion(other))
            for name, key, original in (("time", "rollout/sample_timestamp", times),
                                        ("action", "action", action), ("state", "observations/qpos", q)):
                values = other[key][:]
                if values.shape != original.shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid or truncated replay {key}, got {values.shape}")
                report["replay"][name + "_max_abs_error"] = float(np.abs(values - original).max())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    summary = json.dumps(check(args.episode, args.replay), indent=2, allow_nan=False, ensure_ascii=False)
    print(summary)
    if args.report:
        args.report.write_text(summary + "\n")
