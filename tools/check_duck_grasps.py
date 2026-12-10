"""Measure the actual finger closing axis in the duck frame during each grasp."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from cobot_sim.bimanual import DualIK
from cobot_sim.cameras import HIGH_TILT_XYZ_DEG, default_optical_pose
from cobot_sim.duck_collect import publish
from cobot_sim.duck_grip import grip_failure, grip_metrics
from cobot_sim.robot_files import default_urdf
from cobot_sim.workbench import TABLE_CENTER_M, TABLE_SIZE_M


@lru_cache(maxsize=4)
def high_view(asset):
    """World to default fixed optical frame. Do not infer a missing image edge."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(asset)
    mount, = [p for p in stage.Traverse() if p.GetName() == "mid_camera_link"]
    world = np.asarray(UsdGeom.Xformable(mount).ComputeLocalToWorldTransform(0)).T
    return np.linalg.inv(world @ default_optical_pose("cam_high"))


def projected_grip_angle(view, tcp, axis, gap):
    # The default camera has square pixels, so intrinsics cancel in angles.
    def angle(center, vector):
        ends = center + np.array([[-.5], [.5]]) * vector
        optical = ends @ view[:3, :3].T + view[:3, 3]
        delta = np.diff(optical[:, :2] / optical[:, 2:], axis=0)[0]
        return np.degrees(np.arctan2(delta[1], delta[0]))
    near = np.array(TABLE_CENTER_M) - [TABLE_SIZE_M[0] / 2, 0., 0.]
    edge = angle(near, np.array([0., TABLE_SIZE_M[1], 0.]))
    return float(abs((angle(tcp, axis * gap) - edge + 90.) % 180. - 90.))


def measure(path, dual):
    with h5py.File(path) as f:
        meta = json.loads(f.attrs["metadata_json"])
        scene = meta["scene"]
        arm = scene["arm"]
        q = f["observations/qpos"][:].reshape(-1, 2, 7)[:, arm]
        poses = f["rollout/duck_pose"][:]
        phases = np.char.strip(f["rollout/phase"][:])
    # Evaluate three closed-grip frames and the first three lift frames.
    # Using the actual quaternions accounts for the duck turning on contact.
    ticks = np.r_[np.flatnonzero(phases == b"grip")[-3:], np.flatnonzero(phases == b"lift")[:3]]
    if len(ticks) != 6 or np.any((q[ticks, 6] < .03) | (q[ticks, 6] > .068)):
        raise ValueError(f"{path}: missing closed-grip samples")
    axes = [dual.arms[arm].fk(q[t, :6])[1].apply([1., 0., 0.]) for t in ticks]
    local = Rotation.from_quat(poses[ticks, 3:]).inv().apply(axes)
    # Zero degrees corresponds to head-to-tail and 90 to wing-to-wing.
    angles = np.degrees(np.arctan2(abs(local[:, 0]), abs(local[:, 1])))
    metrics = grip_metrics(dual.arms[arm], q, poses, phases.astype("U"))
    horizontal = "grasp_control" in meta.get("config", {})
    if horizontal:
        config = meta["config"]
        if not config.get("optical") and config.get("high_tilt_xyz_deg") == list(HIGH_TILT_XYZ_DEG):
            t = ticks[2]
            tcp = dual.arms[arm].fk(q[t, :6])[0]
            metrics["projected_edge_deg"] = projected_grip_angle(high_view(config["asset"]), tcp, axes[2], q[t, 6])
        if scene.get("grasp_reference") != "table_edge" or grip_failure(metrics):
            raise ValueError(f"{path}: horizontal grasp failed: {metrics}")
    # The table-edge preference allows oblique contact. Group it by the nearer duck axis.
    if np.max(angles) < (45 if horizontal else 20):
        grasp = "head_tail"
    elif np.min(angles) > (45 if horizontal else 70):
        grasp = "body"
    else:
        raise ValueError(f"{path}: ambiguous grip angles {angles}")
    if grasp != scene.get("grasp", "head_tail"):
        raise ValueError(f"{path}: actual grip differs from planned grip")
    heading = Rotation.from_quat(poses[0, 3:]).as_euler("xyz", degrees=True)[2]
    return dict(episode=path.stem, kind=scene["kind"], arm=arm, paired=scene["paired"],
                grasp=grasp, initial_yaw_deg=float(heading), closing_angle_deg=float(np.median(angles)),
                measured_gap_mm=float(np.median(q[ticks, 6]) * 1000), **metrics)


def check(source, count):
    dual = DualIK(default_urdf())
    paths = sorted((source / "episodes").glob("episode_*.hdf5"))
    if len(paths) != count:
        raise ValueError(f"Expected {count} episodes, found {len(paths)}")
    rows = [measure(path, dual) for path in paths]
    groups = {key: Counter(r["kind"] for r in rows if r["grasp"] == key) for key in ("body", "head_tail")}
    if count % 50 == 0 and groups["body"] != groups["head_tail"]:
        raise ValueError(f"Unbalanced grasps: {groups}")
    report = dict(counts=Counter(r["grasp"] for r in rows), by_scene=groups, episodes=rows)
    publish(source / "grasps.json", report)
    print(json.dumps(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/duck_cup_pi05"))
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    check(args.source, args.count)
