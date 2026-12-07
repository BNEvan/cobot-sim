"""Measure joint directions, gripper opening and fixed links on the loaded robot."""
import ssl
import argparse
from pathlib import Path
import subprocess

from .robot_files import default_usd

import numpy as np

from .control import JOINT_NAMES, physical_targets, robot_state
from .isaac import report


def scan(env):
    import torch
    env.reset(seed=0)
    robot = env.scene["robot"]
    order, _ = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
    static_ids, names = robot.find_bodies(["footprint", "base_link", "(bl|br|mid)_base_link"])
    joint_range = robot.data.joint_pos_limits.torch[0, order].cpu().numpy().reshape(2, 8, 2)
    initial = robot_state(robot.data.default_joint_pos.torch[0, order].cpu().numpy())
    for i in (0, 7):
        initial[i + 1:i + 6] = [1.1, -1.0, 0., .7, 0.]

    def hold(target, periods):
        action = torch.as_tensor(physical_targets(target), device=env.device).view(1, -1)
        for _ in range(periods):
            _, _, terminated, timed_out, _ = env.step(action)
            if terminated.item() or timed_out.item():
                raise RuntimeError("Scene reset during a joint scan")
        return robot.data.joint_pos.torch[0, order].cpu().numpy().copy()

    hold(initial, 16)
    fixed_pose = robot.data.body_pos_w.torch[0, static_ids].cpu().numpy().copy()
    results = []
    maximum_base_drift = 0.
    for arm in range(2):
        for axis in range(6):
            vector_index = arm * 7 + axis
            before = hold(initial, 8)[arm * 8 + axis]
            lower, upper = joint_range[arm, axis]
            target = initial.copy()
            step = .09 if before <= upper - .09 else -.09
            target[vector_index] = np.clip(before + step, lower, upper)
            actual = hold(target, 18)[arm * 8 + axis]
            passed = np.sign(step) * (actual - before) >= .03
            results.append({"joint": JOINT_NAMES[arm * 8 + axis], "before": float(before),
                            "target": float(target[vector_index]), "actual": float(actual), "passed": bool(passed)})
        for gap in (.0, .04, .08):
            target = initial.copy()
            target[arm * 7 + 6] = gap
            actual = hold(target, 18)[arm * 8 + 6:arm * 8 + 8]
            measured = actual[0] - actual[1]
            results.append({"gripper": ("fl", "fr")[arm], "target_gap_m": gap, "measured_gap_m": float(measured),
                            "passed": bool(np.max(np.abs(actual - [gap / 2, -gap / 2])) < .004)})
        delta = robot.data.body_pos_w.torch[0, static_ids].cpu().numpy() - fixed_pose
        maximum_base_drift = max(maximum_base_drift, float(np.linalg.norm(delta, axis=-1).max()))
    passed = all(check["passed"] for check in results) and maximum_base_drift < .001
    return {"status": "passed" if passed else "failed", "fixed_bodies": names,
            "fixed_bodies_maximum_drift_m": maximum_base_drift,
            "settled_fixed_body_positions_m": fixed_pose.tolist(), "checks": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--usd", type=Path, default=default_usd())
    p.add_argument("--device", default="cpu")
    p.add_argument("--report", type=Path, default=Path("runs/asset/joint-scan.json"))
    args = p.parse_args()
    if not args.usd.is_file():
        p.error("The imported robot USD is required")
    if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode:
        raise SystemExit("Isaac Sim requires a visible GPU")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    code = 1
    try:
        from .isaac_compat import unwrap_warp_proxies
        unwrap_warp_proxies()
        from isaaclab.envs import ManagerBasedRLEnv
        from .task import configure
        config = configure(args.usd, args.device, fps=30)
        config.episode_length_s = 30.
        env = ManagerBasedRLEnv(config)
        try:
            data = scan(env)
            report(args.report, data)
            code = 0 if data["status"] == "passed" else 1
        finally:
            env.close()
    except Exception:
        import traceback
        traceback.print_exc()
    app.close(exit_code=code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
