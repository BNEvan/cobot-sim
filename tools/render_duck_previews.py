"""Render new high-camera previews of saved duck trajectories, without changing training data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import traceback

import h5py
import numpy as np

from cobot_sim.cameras import HIGH_TILT_XYZ_DEG, author_cameras
from cobot_sim.control import JOINT_NAMES, physical_targets
from cobot_sim.duck_collect import DualIK, default_urdf, draw, environment, publish
from tools.duck_previews import preview


def render(args):
    import omni.kit.app
    import omni.usd
    import torch
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        "isaacsim.sensors.experimental.rtx", True)
    from cobot_sim.isaac_compat import unwrap_warp_proxies
    unwrap_warp_proxies()
    from isaacsim.sensors.experimental.rtx import CameraSensor

    args.output.mkdir(exist_ok=True, parents=True)
    report_path = args.output / "videos.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else []

    def encode(path, frames):
        clip = preview(path, args.output / "previews", high_frames=frames)
        report.append(dict(clip=clip.name, frames=len(frames), high_tilt_xyz_deg=list(HIGH_TILT_XYZ_DEG),
                           source=path.name, high_source="simulated_state_replay", wrists="original"))
        publish(report_path, report)
        print("SAVED", len(report), clip.name, len(frames), flush=True)

    paths = sorted((args.source / "episodes").glob("episode_*.hdf5"))
    if not paths or args.output.resolve() == args.source.resolve():
        raise ValueError("Select a source with episodes and a separate output directory")
    for path, row in zip(paths, report):
        if (row["source"] != path.name or row["high_tilt_xyz_deg"] != list(HIGH_TILT_XYZ_DEG)
                or not (args.output / "previews" / row["clip"]).is_file()):
            raise ValueError("Inconsistent staging directory")
    with closing(environment(DualIK(default_urdf()), args.output)) as env, ThreadPoolExecutor(1) as pool:
        env.reset()
        camera = author_cameras(omni.usd.get_context().get_stage())["cam_high"]
        sensors = {"cam_high": CameraSensor(camera, resolution=(480, 640), annotators=["rgb"])}
        robot = env.scene["robot"]
        ids, names = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
        if names != list(JOINT_NAMES):
            raise ValueError("Joint order mismatch")
        joints = robot.data.default_joint_pos.torch.clone()
        pending = None
        for path in paths[len(report):]:
            with h5py.File(path, "r") as f:
                meta = json.loads(f.attrs["metadata_json"])
                qpos = f["observations/qpos"][:]
                n = len(qpos)
                if not (meta["success"] and meta["frames"] == n and meta["fps"] == 20
                        and meta["pose_order"] == "xyz_xyzw" and meta["layout"] == "duck-cup"
                        and np.allclose(f["rollout/sample_timestamp"][:], np.arange(n) / 20)):
                    raise ValueError(f"Invalid source {path}")
                poses = [torch.as_tensor(f["rollout/" + key + "_pose"][:], dtype=torch.float32)
                         for key in ("duck", "cup")]
            # Render the measured poses only. No simulation steps, controller actions
            # or writes to the original demonstrations are involved in playback.
            positions = torch.from_numpy(np.stack([physical_targets(q) for q in qpos]))
            frames = np.empty((n, 480, 640, 3), dtype=np.uint8)
            for i in range(n):
                joints[0, ids] = positions[i]
                robot.write_joint_position_to_sim_index(position=joints)
                for obj, pose in zip(("cube", "goal"), poses, strict=True):
                    env.scene[obj].write_root_pose_to_sim_index(root_pose=pose[i:i+1])
                if not i:
                    for _ in range(5):
                        draw(env, sensors, args, advancing=False)
                frames[i] = draw(env, sensors, args, advancing=False)["cam_high"]
                if np.ptp(frames[i, ::8, ::8]) < 8:
                    raise RuntimeError(f"Blank frame {path} at {i}")
            if pending is not None:
                pending.result()
            pending = pool.submit(encode, path, frames)
        if pending is not None:
            pending.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(width=640, height=480, gui=False)
    options = parser.parse_args()
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    try:
        render(options)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()
