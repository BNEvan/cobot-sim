"""Physically collect dual-arm duck transfers in Isaac Sim at 20 Hz."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from typing import NamedTuple
import traceback

import h5py
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .bimanual import DualIK, DOWN
from .cameras import HIGH_TILT_XYZ_DEG
from .control import JOINT_NAMES, physical_targets, robot_state
from .duck_cup import moving_cup, CUP_PHYSICS
from .duck_grip import (GRASP_HEIGHT, GRIP_LIMITS, HOLD_GAP, RUBBER, grip_failure, grip_metrics,
                        pad_clearance, table_edge_error)
from .duck_scenes import horizontal_scene, sample, inside, tilt
from .policy import CAMERAS
from .recording import Episode
from .robot_files import default_urdf, default_usd
from .rollout import camera_sensors, draw
from .workbench import DUCK_LAYOUT, TABLE_CENTER_M, WORKBENCH

Z = TABLE_CENTER_M[2]
FPS = 20
PROMPT = "Pick up the yellow rubber duck and put it into the blue cup."


class Sample(NamedTuple):
    phase: str
    poses: np.ndarray
    tcp: np.ndarray
    state: np.ndarray
    speeds: np.ndarray


class Rejected(Exception):
    pass


def environment(dual, output):
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_visualizers.kit import KitVisualizerCfg
    import isaaclab.sim as sim
    from .task import configure

    cfg = configure(default_usd(), "cpu", mode="gamepad", dual=dual, fps=FPS,
                    layout=DUCK_LAYOUT, workbench=WORKBENCH)
    cfg.scene.goal = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cup",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.55, -.20, Z + .001)),
        spawn=sim.UsdFileCfg(usd_path=moving_cup(output / "moving_cup.usd"),
                             collision_props=sim.CollisionPropertiesCfg(contact_offset=.0008)))
    cfg.sim.visualizer_cfgs = [KitVisualizerCfg(headless=True)]
    env = ManagerBasedRLEnv(cfg)
    env.render_enabled = False
    return env


def solve(arm, previous, point, yaw, gap, *, horizontal=False):
    target = Rotation.from_euler("z", yaw) * DOWN

    def residual(q):
        p, r, _ = arm.fk(q)
        error = table_edge_error(r, q[5], p[2] - Z) if horizontal else .02 * (r.inv() * target).as_rotvec()
        return np.r_[p - point, error]

    bounds = arm.lo + .015, arm.hi - .015
    result = least_squares(residual, np.clip(previous[:6], *bounds), bounds=bounds, max_nfev=60)
    # Check actual pose, independently of the soft wrist preference.
    xyz, orientation, _ = arm.fk(result.x)
    if horizontal and pad_clearance(orientation, xyz[2] - Z) < .001:
        raise Rejected("table_clearance")
    if np.linalg.norm(result.fun[:3]) > .003 or (orientation.inv() * target).magnitude() > .6:
        raise Rejected("unreachable")
    return np.r_[result.x, gap]


class Trial:
    def __init__(self, env, dual):
        import torch
        from pxr import Usd, UsdGeom
        from scipy.spatial import ConvexHull
        from .workbench import PROPS
        stage = Usd.Stage.Open(str(PROPS / "duck.usd"))
        points = np.asarray(UsdGeom.Mesh.Get(stage, "/Duck/Surface").GetPointsAttr().Get())
        self.hull = points[ConvexHull(points).vertices]
        self.torch = torch
        self.env = env
        self.arms = dual.arms
        self.robot = env.scene["robot"]
        self.ids = self.robot.find_joints(list(JOINT_NAMES), preserve_order=True)[0]
        self.ready = np.array([np.r_[arm.ready, .075] for arm in self.arms])
        self.objects = [env.scene[key] for key in ("cube", "goal")]

    def poses(self):
        return np.array([np.r_[obj.data.root_pos_w.torch[0].numpy(), obj.data.root_quat_w.torch[0].numpy()]
                         for obj in self.objects])

    def state(self):
        return robot_state(self.robot.data.joint_pos.torch[0, self.ids].numpy()).reshape(2, 7)

    def reset(self, scene):
        self.env.reset(seed=scene["seed"])
        self.scene = scene
        self.rows = []
        self.command = self.ready.copy()
        for obj, xy, height, yaw in zip(self.objects, (scene["duck"], scene["cup"]),
                                        (.0245, .001), (scene["yaw"], 0), strict=True):
            pose = obj.data.default_root_pose.torch.clone()
            pose[0] = self.torch.tensor([*xy, Z + height, *Rotation.from_euler("z", yaw).as_quat()])
            obj.write_root_pose_to_sim_index(root_pose=pose)
        for _ in range(12):
            self.step(self.ready)

    def step(self, action):
        target = self.torch.tensor(physical_targets(action), dtype=self.torch.float32)
        self.env.step(target[None])

    def observe(self, phase, command):
        state = self.state()
        poses = self.poses()
        tcp = np.array([arm.fk(q[:6])[0] for arm, q in zip(self.arms, state, strict=True)])
        distance = np.linalg.norm(tcp[0] - tcp[1])
        if distance < .15:
            raise Rejected("arm_clearance")
        if np.min(poses[:, 2]) < Z - .01 or tilt(poses[1]) > 25:
            raise Rejected("dropped_or_tipped")
        if not np.isfinite(np.r_[state.ravel(), poses.ravel(), command.ravel()]).all():
            raise Rejected("non_finite")
        if np.abs(state[:, :6] - command[:, :6]).max() > .24:
            raise Rejected("tracking_error")
        velocity = np.array([[np.linalg.norm(obj.data.root_lin_vel_w.torch[0].numpy()),
                              np.linalg.norm(obj.data.root_ang_vel_w.torch[0].numpy())] for obj in self.objects])
        self.rows.append(Sample(phase, poses, tcp, state, velocity))
        if self.recorder is not None:
            frames = draw(self.env, self.sensors, self.args)
            tick = len(self.rows) - 1
            if tick == 0:
                self.first = frames
                rgb = frames["cam_high"].astype(float)
                r, g, b = rgb.transpose(2, 0, 1)
                yellow = (r > 150) & (g > 110) & (b < g * .55)
                blue = (b > 110) & (r < b * .45)
                if yellow.sum() < 160 or blue.sum() < 500:
                    raise Rejected("visibility")
            # A parked wrist can legitimately see an almost static table.
            # Detect repeated frames directly, independent of scene motion.
            for key in CAMERAS:
                image = frames[key]
                if tick and np.array_equal(image, self.last_rgb[key]):
                    raise Rejected("frozen_camera")
                if np.ptp(image[::8, ::8]) < 8:
                    raise Rejected("blank_camera")
            self.last_rgb = frames
            if tick % 10 == 0:
                for key, image in frames.items():
                    delta = np.abs(image.astype(np.int16) - self.first[key]).mean()
                    self.change[key] = max(self.change.get(key, 0.), float(delta))
            diagnostics = dict(duck_pose=poses[0], cup_pose=poses[1], tcp_m=tcp, speeds=velocity,
                               phase=np.bytes_(phase.ljust(16)), cube_pos_m=poses[0, :3],
                               tool_pos_m=tcp[self.scene["arm"]])
            self.recorder.append(tick, state.ravel(), command.ravel(), command.ravel(), frames, diagnostics)
        self.step(command)

    def verify(self, *, horizontal=True):
        arm = self.scene["arm"]
        lifted = []
        for row in self.rows:
            duck = row.poses[0, :3]
            if (row.phase in ("lift", "transfer", "carry") and duck[2] > Z + .125
                    and np.linalg.norm(duck - row.tcp[arm]) < .04 and .03 < row.state[arm, 6] < .068):
                lifted.append(row)
        if len(lifted) < 5:
            raise Rejected("duck_grasp")
        metrics = grip_metrics(self.arms[arm], np.stack([r.state[arm] for r in self.rows]),
                               np.stack([r.poses[0] for r in self.rows]), [r.phase for r in self.rows])
        if horizontal and (failure := grip_failure(metrics)):
            raise Rejected(failure)
        if self.scene["paired"]:
            self.verify_carry(lifted, 1 - arm)

        # Eleven observations span ten intervals, i.e. half a second at 20 Hz.
        for _, (duck, cup), tcp, state, speeds in self.rows[-(FPS // 2 + 1):]:
            if tilt(cup) >= 10 or abs(cup[2] - Z) > .005 or not inside(duck, cup, self.hull):
                raise Rejected("outside_cup")
            released = min(state[:, 6]) >= .064 and np.linalg.norm(tcp - duck[:3], axis=1).min() >= .07
            if (speeds > [.03, .2]).any() or not released:
                raise Rejected("unsettled")
        duck, cup = self.rows[-1].poses
        return dict(frames=len(self.rows), grip_metrics=metrics, final_cup=cup.tolist(), final_duck=duck.tolist(),
                    max_cup_lift_m=float(max(row.poses[1, 2] for row in self.rows) - Z),
                    min_tcp_distance_m=float(min(np.linalg.norm(row.tcp[0] - row.tcp[1]) for row in self.rows)),
                    max_duck_lift_m=float(max(row.poses[0, 2] for row in self.rows) - Z - .0225))

    def verify_carry(self, lifted, arm):
        # Require both objects to be in the air during horizontal cup travel.
        carry = []
        for row in lifted:
            cup = row.poses[1]
            if (row.phase == "carry" and cup[2] > Z + .012 and .001 < row.state[arm, 6] < .02
                    and np.linalg.norm(row.tcp[arm, :2] - cup[:2]) < .07):
                carry.append(cup[:2])
        if len(carry) < 6 or np.linalg.norm(carry[0] - carry[-1]) < .11:
            raise Rejected("cup_carry")
        if abs(self.rows[-1].poses[1, 1]) > .052:
            raise Rejected("off_center")
        positions = np.array([row.tcp for row in self.rows])
        moving = np.linalg.norm(np.diff(positions, axis=0), axis=2) > .0006
        if moving.all(axis=1).sum() < 6:
            raise Rejected("no_overlap")

    def move(self, phase, goals, seconds=.4, dwell=.3):
        start = self.command.copy()
        end = start.copy()
        for i, goal in goals.items():
            if goal is None:
                end[i] = self.ready[i]
            else:
                xy, height, yaw, gap = goal
                end[i] = solve(self.arms[i], start[i], np.r_[xy, Z + height], yaw, gap,
                               horizontal=i == self.scene["arm"])
        seconds = max(seconds, np.abs(end[:, :6] - start[:, :6]).max() / .53)
        count = int(np.ceil(seconds * FPS))
        for k in range(1, count + round(dwell * FPS) + 1):
            t = min(k / count, 1.)
            self.command = start + (end - start) * (t * t * (3 - 2*t))
            self.observe(phase, self.command)
        p = self.poses()
        if phase == "lift" and p[0, 2] < Z + .12:
            raise Rejected("lost_duck")
        if self.scene["paired"] and phase in ("carry", "lift") and p[1, 2] < Z + .015:
            raise Rejected("lost_cup")

    def play(self, scene, recorder=None, replay=None):
        self.reset(scene)
        self.recorder = recorder
        self.change = {}
        if recorder is not None:
            for _ in range(5):
                draw(self.env, self.sensors, self.args, advancing=False)
        if replay is not None:
            for phase, command in replay:
                self.observe(phase, command.reshape(2, 7))
            return self.verify(horizontal=scene.get("grasp_reference") == "table_edge")
        duck_arm = scene["arm"]
        cup_arm = 1 - duck_arm
        duck, cup = self.poses()[:, :2]
        grasp_height, hold_gap = GRASP_HEIGHT, HOLD_GAP
        depth = scene["depth"]
        # Pinch the outer side of the cup wall. A finger fits inside the
        # opening while the opposing pad presses on the outside of the rim.
        offset = np.array([0, self.arms[cup_arm].sign * .042])
        rim = cup + offset
        dest = np.array(scene["dest"]) + offset

        def simultaneous(duck_goal, cup_goal):
            goals = {duck_arm: duck_goal}
            if scene["paired"]:
                goals[cup_arm] = cup_goal
            return goals

        self.move("approach", simultaneous((duck, .10, 0, .075), (rim, .158, 0, .046)))
        self.move("descend", simultaneous((duck, grasp_height, 0, .075), (rim, depth, 0, .046)), .75)
        self.move("grip", simultaneous((duck, grasp_height, 0, hold_gap), (rim, depth, 0, 0)))
        self.move("lift", simultaneous((duck, .171, 0, hold_gap), (rim, depth + .035, 0, 0)), 1.25)
        if scene["paired"]:
            self.move("carry", {cup_arm: (dest, depth + .035, 0, 0)}, 1.65)
            self.move("land", {cup_arm: (dest, depth, 0, 0)}, .55)
            self.move("open", {cup_arm: (dest, depth, 0, .042)})
            self.move("clear", {cup_arm: (dest, .16, 0, .042)}, .7)
            self.move("return", {cup_arm: None})
        # Read the settled pose after the other hand has left the shared area.
        target = self.poses()[1, :2].copy()
        self.move("transfer", {duck_arm: (target, .173, 0, hold_gap)}, 1.2)
        self.move("lower", {duck_arm: (target, .145, 0, hold_gap)})
        self.move("release", {duck_arm: (target, .145, 0, .075)})
        self.move("withdraw", {duck_arm: (target, .18, 0, .075)}, dwell=.85)
        return self.verify()


def publish(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2))
    staging.replace(path)


def project_info(scenes):
    kinds = {"near": "同侧", "cross": "跨区", "middle": "中间", "far": "远距离协作", "diagonal": "对角线协作"}
    labels = {}
    for i, scene in enumerate(scenes):
        side = "右手" if scene["arm"] else "左手"
        grip = "夹身体两侧" if scene.get("grasp") == "body" else "夹头尾"
        labels[f"episodes/episode_{i:06}.hdf5"] = f"{kinds[scene['kind']]} · {side}{grip}"
    return dict(name="小黄鸭入杯", replay=False, teaching=False, legacy_query="duck", labels=labels)


def replay_file(trial, path):
    with h5py.File(path) as f:
        scene = json.loads(f.attrs["metadata_json"])["scene"]
        moves = f["action"][:]
        phases = [v.decode().strip() for v in f["rollout/phase"][:]]
        states = f["observations/qpos"][:]
        reference = np.stack([f["rollout/duck_pose"][:, :3], f["rollout/cup_pose"][:, :3]], axis=1)
    try:
        metrics = trial.play(scene, replay=zip(phases, moves, strict=True))
    except Rejected as exc:
        metrics = dict(error=str(exc))
    if not trial.rows:
        return metrics
    poses = np.array([row.poses for row in trial.rows])
    count = len(poses)
    position_error = np.linalg.norm(poses[:, :, :3] - reference[:count], axis=-1)
    metrics["max_position_error_m"] = position_error.max(axis=0).tolist()
    metrics["final_position_error_m"] = position_error[-1].tolist()
    metrics["final_duck"] = poses[-1, 0].tolist()
    metrics["final_cup"] = poses[-1, 1].tolist()
    error = np.array([row.state.ravel() for row in trial.rows]) - states[:count]
    metrics["state_rmse"] = float(np.sqrt(np.mean(error**2)))
    return metrics


def capture(trial, args):
    output = args.output
    episodes = output / "episodes"
    episodes.mkdir(exist_ok=True)
    # Keep the default-camera config comparable with existing recordings on resume.
    config = dict(seed=args.seed, fps=FPS, optical=None, optical_sha256=None,
                  high_tilt_xyz_deg=list(HIGH_TILT_XYZ_DEG),
                  asset=str(default_usd()), workbench=str(WORKBENCH), cup_physics=CUP_PHYSICS,
                  duck_physics=RUBBER, grasp_control=dict(reference="table_edge", height_m=GRASP_HEIGHT,
                                                         gap_m=HOLD_GAP, limits=GRIP_LIMITS))
    if args.preview_from:
        with h5py.File(args.preview_from) as source:
            config["preview_scene"] = horizontal_scene(json.loads(source.attrs["metadata_json"])["scene"])
        config["seed"] = config["preview_scene"]["seed"]
    successes = []
    failures = Counter()
    attempts = output / "failures.jsonl"
    if attempts.exists():
        failures.update(json.loads(line)["reason"] for line in attempts.read_text().splitlines())
    for path in sorted(episodes.glob("episode_*.hdf5")):
        with h5py.File(path) as f:
            meta = json.loads(f.attrs["metadata_json"])
            if (meta["config"] != config or not meta["success"] or len(f["action"]) != meta["frames"]
                    or path.name != f"episode_{len(successes):06}.hdf5"):
                raise ValueError(f"Cannot resume inconsistent recording {path}")
            successes.append(meta)

    def report():
        total = len(successes) + failures.total()
        frames = sum(s["frames"] for s in successes)
        scenes = [s["scene"] for s in successes]
        publish(output / "scenes.json", scenes)
        info = project_info(scenes)
        if output.name != "duck_cup_pi05" or args.preview_from:
            info.pop("legacy_query")
            info["name"] = "小黄鸭 · 水平夹取"
        publish(output / "project.json", info)
        publish(output / "summary.json", dict(config=config, successes=len(successes), attempts=total,
                success_rate=len(successes)/total if total else 0, failures=failures, frames=frames,
                mean_seconds=frames/FPS/max(1,len(successes)), episodes=successes))

    report()
    while len(successes) < args.count:
        index = len(successes)
        path = episodes / f"episode_{index:06}.hdf5"
        seed = config["seed"] + index + failures.total()
        scene = config.get("preview_scene") or sample(index, seed, [m["scene"] for m in successes])
        if args.preview_from:
            scene = dict(scene, seed=seed)
        meta = dict(config=config, scene=scene, seed=seed, layout=DUCK_LAYOUT, mode="duck_collect",
                    fps=FPS, prompt=PROMPT, optical=config["optical"], pose_order="xyz_xyzw")
        try:
            if scene is None:
                raise Rejected("sampling")
            print("BEGIN", index, scene, flush=True)
            with Episode(path, FPS, meta, background=True) as recorder:
                meta.update(trial.play(scene, recorder))
                moving = CAMERAS if scene["paired"] else (CAMERAS[0], CAMERAS[1 + scene["arm"]])
                if any(trial.change[key] < 1. for key in moving):
                    raise Rejected("frozen_camera")
                meta.update(success=True, result="placed", image_change=trial.change)
        except Rejected as exc:
            reason = str(exc)
            failures[reason] += 1
            with attempts.open("a") as log:
                log.write(json.dumps(dict(seed=seed, index=index, scene=scene, reason=reason))+"\n")
            print("REJECT", index, seed, reason, flush=True)
            report()
            if args.preview_from:
                raise
            if failures.total() > 100 + 10*index:
                raise RuntimeError("Repeated collection failures, see failures.jsonl")
            continue
        successes.append(meta)
        report()
        print("SAVED", index, meta["frames"], meta["image_change"], flush=True)


def run(args):
    import omni.kit.app
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        "isaacsim.sensors.experimental.rtx", True)
    from .isaac_compat import unwrap_warp_proxies
    unwrap_warp_proxies()
    dual = DualIK(default_urdf())
    for arm in dual.arms:
        arm.ready = solve(arm, arm.ready, [.405, arm.sign * .395, Z + .172], 0, .075)[:6]
    with closing(environment(dual, args.output)) as env:
        trial = Trial(env, dual)
        env.reset()
        if args.replay:
            results = {}
            for path in args.replay:
                results[path.name] = replay_file(trial, path)
                print("REPLAY", path.name, results[path.name])
                publish(args.output / "replay.json", results)
            return
        trial.args = args
        trial.sensors = camera_sensors(args.width, args.height)
        capture(trial, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/duck_cup_pi05"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--original-view", action="store_true", help=argparse.SUPPRESS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--replay", nargs="+", type=Path)
    source.add_argument("--preview-from", type=Path, help="Record one fresh demonstration from a saved starting layout")
    parser.set_defaults(width=640, height=480, gui=False)
    args = parser.parse_args()
    if args.preview_from:
        args.count = 1
    if args.count < 1 or args.seed < 0:
        parser.error("Require a positive count and nonnegative seed")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()
