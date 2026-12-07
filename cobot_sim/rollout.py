"""Run a Cobot script, desktop teleop, recorded motion, or OpenPI policy."""
import ssl  # Load OpenSSL in the isolated Isaac interpreter before Kit.
import argparse
import json
import time
from contextlib import ExitStack, closing
from pathlib import Path
import subprocess

import numpy as np

from .control import JOINT_NAMES, command, physical_targets, robot_state
from .isaac import read_rgb, report
from .placement import POLICY_SECONDS, placement_summary
from .policy import CUBE_PROMPT, Policy, observation, policy_context
from .recording import Episode, replay_frames
from .workbench import CUBE_LAYOUTS
from .robot_files import default_urdf, default_usd


def scene_profile(mode, layout=None, recorded=None, *, gamepad=False, manual_replay=False):
    """Share the teaching scene without changing policy actions or termination."""
    default = "original" if mode == "replay" else "center-left"
    layout = layout or (recorded or {}).get("layout", default)
    if gamepad or manual_replay:
        return layout, "gamepad"
    if mode == "policy" and layout == "center-left":
        return layout, "policy_ready"
    return layout, {"teleop": "ik", "script": "expert"}.get(mode, "joint")


def camera_sensors(width, height, optical, top_down=False, review_views=False):
    import omni.usd
    from isaacsim.sensors.experimental.rtx import CameraSensor
    from .cameras import author_cameras, author_review_cameras

    stage = omni.usd.get_context().get_stage()
    paths = author_cameras(stage, width, height, optical)
    if top_down or review_views:
        paths.update(author_review_cameras(stage, width, height, overhead_only=not review_views))
    return {name: CameraSensor(path, resolution=(height, width), annotators=["rgb"])
            for name, path in paths.items()}


class Desktop:
    def __init__(self, point):
        import carb.input
        import omni.appwindow
        self.point = point.copy()
        self.gap = .075
        self.input = carb.input.acquire_input_interface()
        self.keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self.keys = carb.input.KeyboardInput

    def next(self, tcp, dt):
        pressed = lambda key: self.input.get_keyboard_value(self.keyboard, getattr(self.keys, key)) > .5
        direction = np.array([pressed("W") - pressed("S"), pressed("D") - pressed("A"),
                              pressed("E") - pressed("Q")])
        self.point += direction * dt * .12
        if pressed("F"):
            self.gap = .010
        if pressed("R"):
            self.gap = .075
        return self.point.copy(), self.gap


def draw(env, sensors, args, *, advancing=True, publish=True):
    import omni.kit.app
    rt = getattr(args, "runtime", None) if publish else None
    review = rt and rt.review.begin()
    # A cold RTX shader cache may take seconds to deliver the first RGB frame.
    # Keep physics frozen while Kit finishes initializing the render products.
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        env.sim.render()
        # The headless KitVisualizer skips scene publication and app.update().
        # Publish the current PhysX transforms to Fabric before rendering the
        # standalone RTX sensors. Pumping Kit alone only changes sampling noise.
        if not args.gui:
            import carb.settings
            env.sim.forward()
            # SimulationApp can advance PhysX again during an app update.
            # Use Kit's actual settings even when Lab's manager is standalone.
            settings = carb.settings.get_settings()
            key = "/app/player/playSimulations"
            previous = settings.get(key)
            settings.set_bool(key, False)
            try:
                omni.kit.app.get_app().update()
            finally:
                settings.set_bool(key, True if previous is None else bool(previous))
        images = read_rgb(sensors, args.width, args.height)
        if images is not None:
            if rt:
                if review:
                    rt.review.finish(time.monotonic())
                rt.show(images, advancing=advancing)
            return images
        time.sleep(0.005)
    missing = [key for key, sensor in sensors.items() if sensor.get_data("rgb")[0] is None]
    raise RuntimeError(f"RGB render timed out after 30 s, missing {missing}")


def run_episode(env, args, seed, sensors, ctx, client=None, ros=None):
    import torch
    from .task import end_effector, goal_position, local_cube, tool_target_in_base

    env.reset(seed=seed)
    goal = np.array(goal_position(env))
    cube_start = local_cube(env)[0].cpu().numpy().copy()
    robot = env.scene["robot"]
    indices, names = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
    if names != list(JOINT_NAMES):
        raise ValueError(f"Unexpected simulator joint order: {names}")
    position = lambda: robot_state(robot.data.joint_pos.torch[0, indices].cpu().numpy())
    targets = lambda: robot_state(robot.data.joint_pos_target.torch[0, indices].cpu().numpy())
    limits = robot.data.joint_pos_limits.torch[0, indices].cpu().numpy().reshape(2, 8, 2)
    bounds = np.empty((2, 7, 2))
    bounds[:, :6, :] = limits[:, :6, :]
    bounds[:, 6, :] = [0, .08]
    bounds = bounds.reshape(14, 2).T
    previous = position()
    initial_tool = end_effector(env)[0].cpu().numpy().copy()
    initial_base = robot.data.root_pos_w.torch[0].cpu().numpy().copy()
    if args.mode == "replay":
        saved_state, stamps, moves, valid = replay_frames(args.replay)
        if not valid.any():
            raise ValueError("All replay actions are invalid")
        default_joint_pos = robot.data.default_joint_pos.torch.clone()
        default_joint_pos[0, indices] = torch.as_tensor(physical_targets(saved_state), device=env.device)
        robot.write_joint_position_to_sim_index(position=default_joint_pos)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(default_joint_pos))
        robot.set_joint_position_target_index(target=default_joint_pos)
        env.scene.write_data_to_sim()
        env.scene.update(0)
        previous = saved_state
        ticks = int(round(stamps[-1] * args.fps)) + 1
    else:
        ticks = args.fps * (args.policy_seconds if args.mode == "policy" else 25)

    if args.mode == "script":
        from .expert import CubeExpert
        source = CubeExpert(args.urdf, cube_start, goal, previous, args.fps)
    if args.mode == "teleop":
        source = Desktop(end_effector(env)[0].cpu().numpy())

    if args.mode == "policy":
        robot.actuators.target_command.set_position_index(value=robot.data.joint_pos.torch.clone())
        env.scene.write_data_to_sim()
        # The first valid RTX frame can still show the authored gripper pose
        # or the preceding episode. Flush the render pipeline at the reset
        # pose before sending tick zero, without simulating or recording steps.
        for _ in range(4):
            draw(env, sensors, args, advancing=False, publish=False)

    metadata = {"mode": args.mode, "seed": seed, "fps": args.fps, "asset": str(args.usd),
                "initial_tool_m": initial_tool.tolist(), "initial_articulation_base_m": initial_base.tolist(),
                "layout": args.layout, "cube_start_m": cube_start.tolist(), "target_m": goal.tolist(),
                "checkpoint": args.model_id if client is not None else None, "endpoint": args.endpoint,
                "camera_profile": "calibration_file" if args.optical else "approximate_table_centered",
                "randomized": args.randomized, "device": args.device,
                "prompt": args.prompt, "execute_steps": args.execute_steps, "rtc_min_execution_horizon": args.rtc_horizon,
                "rotation_step_rad": args.rotation_step, "gripper_step_m": args.gripper_step,
                "timings": []}
    if args.mode == "policy":
        metadata.update(policy_context(args.model_id, args.prompt))
        metadata.update(policy_seconds=args.policy_seconds, center_success_s=None, full_success_s=None)
    recorder = ctx.enter_context(Episode(args.output / f"episode_{seed:04}.hdf5", args.fps, metadata))
    chunk = []
    rtc = None
    if client is not None and args.rtc:
        from .rtc import SimTickRtc
        rtc = ctx.enter_context(closing(SimTickRtc(client, args.rtc_horizon)))
        metadata["timings"] = rtc.log
        metadata["execution_mode"] = "rtc"
    elif client is not None:
        metadata["execution_mode"] = "sync"
    cube = local_cube(env)[0].cpu().numpy().copy()
    tcp = end_effector(env)[0].cpu().numpy().copy()
    highest = float(cube[2])
    approached = lifted = transported = False
    result = "end_of_recording" if args.mode == "replay" else "timeout"
    for tick in range(ticks):
        if args.runtime and not args.runtime.wait(env,tick):
            result = "stopped"
            break
        state = position()
        diagnostics = {
            "cube_pos_m": local_cube(env)[0].cpu().numpy().copy(),
            "tool_pos_m": end_effector(env)[0].cpu().numpy().copy(),
            "base_pos_m": robot.data.root_pos_w.torch[0].cpu().numpy().copy(),
        }
        frames = draw(env, sensors, args)
        if ros is not None:
            ros.send(tick, args.fps, JOINT_NAMES, robot.data.joint_pos.torch[0, indices].cpu().numpy(), frames)
        if args.mode == "policy":
            obs = observation(state, frames, args.prompt)
            try:
                if rtc is not None:
                    request = rtc.next(obs, tick)
                else:
                    if not len(chunk):
                        chunk, timing = client.infer(obs)
                        chunk = chunk[:args.execute_steps]
                        metadata["timings"].append(timing)
                    request, chunk = chunk[0], chunk[1:]
                applied = command(request, previous, bounds, args.rotation_step, args.gripper_step)
            except (TimeoutError, OSError, RuntimeError, ValueError) as exc:
                metadata["policy_error"] = str(exc)
                result = "policy_timeout" if isinstance(exc, TimeoutError) else "policy_error"
                break
            action = physical_targets(applied)
        elif args.mode == "script":
            request = source.next()
            applied = np.clip(request, *bounds)
            action = physical_targets(applied)
        elif args.mode == "replay":
            row = np.searchsorted(stamps, tick / args.fps + 1e-8, side="right") - 1
            request = moves[row] if valid[row] else previous
            applied = np.clip(request, *bounds)
            action = physical_targets(applied)
        else:
            point, gap = source.next(end_effector(env)[0].cpu().numpy(), 1. / args.fps)
            local = torch.as_tensor(point, dtype=torch.float32, device=env.device).reshape(1, 3)
            target = tool_target_in_base(env, local)[0].cpu().numpy()
            action = [*target, gap / 2, -gap / 2]

        _, _, terminal, timeout, _ = env.step(torch.as_tensor(np.array(action), dtype=torch.float32,
                                                               device=env.device).reshape(1, -1))
        if args.mode == "teleop":
            applied = targets()
            request = applied
        previous = applied
        if args.mode == "policy":
            post_cube, post_tcp, center, full = env._cobot_placement
            cube = post_cube[0].cpu().numpy()
            tcp = post_tcp[0].cpu().numpy()
            for name, reached in (("center", center.item()), ("full", full.item())):
                key = name + "_success_s"
                if reached and metadata[key] is None:
                    metadata[key] = (tick + 1) / args.fps
                diagnostics["post_step_" + name + "_placed"] = np.bool_(reached)
        else:
            cube = local_cube(env)[0].cpu().numpy()
            tcp = end_effector(env)[0].cpu().numpy()
        recorder.append(tick, state, request, applied, frames, diagnostics)
        highest = max(highest, float(cube[2]))
        approached |= np.linalg.norm(tcp - cube) < .07
        lifted |= highest > goal[2] + .045
        transported |= lifted and np.linalg.norm(cube[:2] - goal[:2]) < .08
        if args.manual_replay:
            from .task import placed,dropped
            if placed(env,require_left=False).item():
                result = "placed"
                approached = lifted = transported = True
            elif dropped(env).item() and result!="placed":
                result = "dropped"
        elif terminal.item() or timeout.item():
            success = full.item() if args.mode == "policy" else env.termination_manager.get_term("success").item()
            if success:
                result = "placed"
                approached = lifted = transported = True
                if args.mode != "policy":
                    cube = diagnostics["cube_pos_m"]
                    tcp = diagnostics["tool_pos_m"]
            elif terminal.item():
                result = "dropped"
            break
    if args.mode == "policy":
        metadata.update(center_success=metadata["center_success_s"] is not None,
                        full_success=metadata["full_success_s"] is not None,
                        elapsed_sim_s=recorder.count / args.fps)
    metadata.update(result=result, approached=bool(approached), lifted=bool(lifted), transported=bool(transported),
                    success=result == "placed", peak_cube_z_m=highest,
                    final_cube_m=cube.tolist(), last_tool_point_m=tcp.tolist(),
                    last_expert_phase=source.phase if args.mode == "script" else None)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("script", "teleop", "policy", "replay"))
    p.add_argument("--usd", type=Path, default=default_usd())
    p.add_argument("--urdf", type=Path)
    p.add_argument("--output", type=Path, default=Path("runs/rollouts"))
    p.add_argument("--device", default="cpu", help="Physics device; the RTX render path still uses the GPU")
    p.add_argument("--endpoint")
    p.add_argument("--ros-domain-id", type=int)
    p.add_argument("--optical", type=Path)
    p.add_argument("--workbench", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--layout", choices=CUBE_LAYOUTS, help="Select the cube and placement-pad positions")
    p.add_argument("--seed", type=int)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--execute-steps", type=int, choices=range(1, 51), default=10)
    p.add_argument("--policy-seconds", type=int, default=POLICY_SECONDS,
                   help="Maximum simulation seconds per OpenPI episode (default: %(default)s)")
    p.add_argument("--rtc", action="store_true")
    p.add_argument("--rtc-horizon", type=int, default=25)
    p.add_argument("--rotation-step", type=float, default=.01)
    p.add_argument("--gripper-step", type=float, default=.2)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--randomized", action="store_true")
    p.add_argument("--videos", action="store_true", help="Encode the recorded camera streams as MP4")
    p.add_argument("--top-down", action="store_true", help="Record an additional fixed overhead review view")
    p.add_argument("--review-views", action="store_true", help="Record the overhead and four fixed workcell views")
    p.add_argument("--fps", type=int, choices=(20, 30))
    p.add_argument("--input", choices=["keyboard","gamepad"],default="keyboard")
    p.add_argument("--gui",action=argparse.BooleanOptionalAction,default=None)
    p.add_argument("--channel")
    p.add_argument("--prompt")
    p.add_argument("--model-id",default="external")
    args = p.parse_args()
    args.urdf = args.urdf or default_urdf(args.usd)
    if args.policy_seconds < 1:
        p.error("--policy-seconds must be a positive integer")
    gamepad = args.mode=="teleop" and args.input=="gamepad"
    if args.gui is None:
        args.gui = args.mode == "teleop" and not gamepad
    if gamepad and not args.channel:
        p.error("Start gamepad teaching through python -m cobot_sim.console")
    if args.mode=="teleop" and not gamepad and not args.gui:
        p.error("Keyboard requires --gui")
    recorded = {}
    if args.mode == "replay" and args.replay:
        import h5py
        with h5py.File(args.replay, "r") as capture:
            recorded = json.loads(capture.attrs.get("metadata_json", "{}"))
            args.fps = args.fps or int(capture.attrs.get("fps", 30))
        args.randomized = args.randomized or bool(recorded.get("randomized"))
    if args.mode == "policy":
        context = policy_context(args.model_id, args.prompt)
        args.prompt = context["prompt"]
        print("Policy evaluation:", json.dumps(context), flush=True)
    elif args.mode == "replay":
        args.prompt = recorded.get("prompt") or args.prompt or CUBE_PROMPT
    else:
        args.prompt = args.prompt or CUBE_PROMPT
    args.manual_replay = recorded.get("mode")=="gamepad"
    if args.mode=="replay" and args.replay:
        with h5py.File(args.replay,"r") as f:
            stamps = f["rollout/sample_timestamp"]
            args.manual_replay |= bool(len(stamps)>args.fps*25 or (len(stamps) and stamps[-1]-stamps[0]>=25))
            if args.optical is None and recorded.get("optical"):
                args.optical=Path(recorded["optical"])
    args.seed = args.seed if args.seed is not None else int(recorded.get("seed", 1000))
    args.fps = args.fps or (20 if args.mode == "policy" else 30)
    args.layout, profile = scene_profile(args.mode, args.layout, recorded, gamepad=gamepad,
                                         manual_replay=args.manual_replay)
    if args.layout not in CUBE_LAYOUTS:
        p.error(f"Unknown recorded layout {args.layout!r}")
    if not args.usd.is_file() or min(args.episodes, args.execute_steps, args.width, args.height) < 1:
        p.error("A valid USD and positive limits are required")
    if args.rtc and (args.mode != "policy" or not 0 < args.rtc_horizon < 50):
        p.error("RTC requires policy mode and a horizon between 1 and 49")
    if args.seed < 0:
        p.error("Seed must be nonnegative")
    if (args.mode == "policy") != bool(args.endpoint) or (args.mode == "replay") != bool(args.replay):
        p.error("Pass --endpoint only for policy, and --replay only for replay")
    gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, check=False)
    if gpu.returncode:
        raise SystemExit("Isaac Sim requires a GPU visible to this process")
    if args.device.startswith("cuda"):
        # KitLauncher connects Isaac Lab's settings backend before PhysX creates
        # its tensor views, including /physics/suppressReadback for CUDA.
        from isaaclab_physx.app import KitLauncher
        app = KitLauncher({"headless": not args.gui, "device": args.device, "enable_cameras": True})
    else:
        # KitLauncher's camera experience on CPU PhysX can leave the RTX
        # articulation at its initial pose even as sensor frame IDs advance.
        # SimulationApp publishes the CPU poses and supports live review products.
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": not args.gui})
    try:
        import omni.kit.app
        extensions = omni.kit.app.get_app().get_extension_manager()
        extensions.set_extension_enabled_immediate("isaacsim.sensors.experimental.rtx", True)
        from .isaac_compat import unwrap_warp_proxies
        unwrap_warp_proxies()
        from isaaclab.envs import ManagerBasedRLEnv
        from .task import configure
        dual = None
        if profile in {"gamepad", "policy_ready"}:
            from .bimanual import DualIK
            dual = DualIK(args.urdf)
        with ExitStack() as stack:
            from isaaclab_visualizers.kit import KitVisualizerCfg
            cfg = configure(args.usd, args.device, mode=profile, dual=dual, fps=args.fps,
                            seed=args.seed, randomized=args.randomized, workbench=args.workbench, layout=args.layout)
            cfg.sim.visualizer_cfgs = [KitVisualizerCfg(headless=not args.gui)]
            if args.mode == "policy":
                cfg.episode_length_s = float(args.policy_seconds)
                cfg.terminations.success.params["track_center"] = True
            if not args.manual_replay and recorded.get("mode") in {"script", "teleop"}:
                cfg.terminations.success.params = {"require_left": True}
            env = ManagerBasedRLEnv(cfg)
            stack.callback(env.close)
            # draw() owns the RGB sampling point. Avoid pumping Kit again
            # inside the physics step between consecutive observations.
            if gamepad or args.manual_replay:
                env.render_enabled = False
            env.reset(seed=args.seed)
            print(f"Physics tensors: robot={env.scene['robot'].data.joint_pos.torch.device}, "
                  f"cube={env.scene['cube'].data.root_pos_w.torch.device}", flush=True)
            sensors = camera_sensors(args.width, args.height, args.optical, args.top_down, args.review_views)
            ros = None
            if args.ros_domain_id is not None:
                from .ros_bridge import RosTelemetry
                ros = stack.enter_context(closing(RosTelemetry(args.ros_domain_id)))
            args.runtime = None
            if args.channel:
                from .session import Runtime,teach
                args.runtime = stack.enter_context(closing(Runtime(args)))
            if gamepad:
                report(args.output/"summary.json",teach(env,args,sensors,dual,args.runtime,ros))
                stack.close()
                app.close()
                return
            results = []
            for seed in range(args.seed, args.seed + args.episodes):
                if args.mode == "policy" and args.runtime:
                    args.runtime.placement = placement_summary(results)
                with ExitStack() as episode:
                    client = None
                    if args.endpoint:
                        try:
                            client = episode.enter_context(closing(Policy(args.endpoint, args.timeout)))
                        except (OSError, RuntimeError, ValueError) as exc:
                            results.append({"seed": seed, "result": "connection_failed", "policy_error": str(exc),
                                            "approached": False, "lifted": False, "transported": False, "success": False,
                                            "center_success": False, "full_success": False,
                                            "center_success_s": None, "full_success_s": None, "elapsed_sim_s": 0.})
                            continue
                    results.append(run_episode(env, args, seed, sensors, episode, client, ros))
                if args.runtime and args.runtime.stop:
                    break
                capture = args.output / f"episode_{seed:04}.hdf5"
                if args.videos and capture.is_file():
                    from .video import export_video
                    export_video(capture, args.output / f"video_{seed:04}")
            completed = sum(row["result"] not in {"connection_failed", "policy_timeout", "policy_error"} for row in results)
            summary = {"episodes": results, "completed": completed, "completion_rate": completed / len(results)}
            if args.mode == "policy":
                summary.update(context)
                summary.update(placement_summary(results), policy_seconds=args.policy_seconds)
                if args.runtime:
                    args.runtime.placement = placement_summary(results)
                    args.runtime.status("ended", force=True)
            for key in ("approached", "lifted", "transported", "success"):
                summary[f"{key}_rate"] = sum(row[key] for row in results) / len(results)
            report(args.output / "summary.json", summary)
    except Exception:
        import traceback
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()


if __name__ == "__main__":
    main()
