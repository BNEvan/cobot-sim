"""Interactive teaching loop and web-controlled rollout session."""

import time
from contextlib import ExitStack

from . import ipc
from .control import JOINT_NAMES, physical_targets, robot_state
from .pads import bound
from .preview import Frames, Reviews
from .recording import Episode


class Runtime:
    def __init__(self, args):
        ipc.setup()
        self.frames = Frames()
        self.review = Reviews(self.frames, args.output)
        self.channel = args.channel
        self.started = time.monotonic()
        self.rate_start = self.started
        self.last_status = self.count = self.fps = 0
        self.paused = self.stop = False
        self.warnings = []
        self.timings = {}
        self.placement = None
        self.args = args

    def close(self):
        self.review.close()
        self.frames.close()

    def commands(self):
        todo = []
        for cmd in ipc.drain(self.channel):
            op = cmd["op"]
            if op == "review":
                self.review.configure(cmd["on"], cmd["width"], cmd["hz"], cmd["record"], cmd.get("cameras"))
            elif op == "stop":
                self.stop = True
            else:
                todo.append(op)
        return todo

    def status(self, state, *, force=False, **info):
        now = time.monotonic()
        if not force and now - self.last_status < 0.09:
            return
        if self.placement is not None:
            info["placement"] = dict(self.placement, total=self.args.episodes, seconds=self.args.policy_seconds)
        if now - self.rate_start > 1:
            self.fps = self.count / (now - self.rate_start)
            self.rate_start, self.count = now, 0
        self.last_status = now
        ipc.publish(
            self.channel,
            dict(
                state=state,
                time=now,
                fps=round(self.fps, 1),
                speed=round(self.fps / self.args.fps, 2),
                device=self.args.device,
                target_fps=self.args.fps,
                timing_ms=self.timings,
                review=bool(self.review.products),
                review_settings=self.review.settings,
                review_hz=self.review.rates(now),
                warnings=self.warnings + ([self.review.warning] if self.review.warning else []),
                **info,
            ),
        )

    def show(self, frames, *, advancing):
        for name, rgb in frames.items():
            self.frames.put(name, rgb)
        if advancing:
            self.count += 1

    def wait(self, env, tick):
        while True:
            for op in self.commands():
                if op in ("pause", "resume"):
                    self.paused = op == "pause"
            self.status("paused" if self.paused else "running", tick=tick)
            if not self.paused or self.stop:
                return not self.stop
            env.sim.render()
            time.sleep(0.025)


class Capture:
    def __init__(self):
        self.writer = None
        self.stack = None
        self.events = []
        self.ended = False

    def begin(self, path, fps, meta):
        self.events = []
        self.stack = ExitStack()
        self.writer = self.stack.enter_context(Episode(path, fps, dict(meta, events=self.events), background=True))
        self.ended = False

    def event(self, name, tick):
        if self.writer:
            self.events.append(dict(name=name, frame=self.writer.count, sim_tick=tick, wall=time.time()))

    def finish(self, save):
        if not self.writer:
            return
        if save and self.writer.count < 2:
            raise ValueError("至少需要两帧")
        if save:
            self.stack.close()
        else:
            self.stack.__exit__(RuntimeError, RuntimeError("discard"), None)
        self.writer = self.stack = None
        self.ended = False


def teach(env, args, sensors, dual, rt, ros=None):
    import torch
    from .bimanual import LIMITS

    from .rollout import draw
    from .task import dropped, local_cube, placed

    robot = env.scene["robot"]
    ids, names = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
    if names != list(JOINT_NAMES):
        raise ValueError("joint order")
    cap = Capture()
    dt = 1 / args.fps
    joints = lambda: robot.data.joint_pos.torch[0, ids].cpu().numpy().copy()

    def reset():
        env.reset(seed=args.seed)
        dual.reset()
        state = robot_state(joints())
        return state, 0, set()

    previous, tick, events = reset()
    generation = None
    settled = 0
    paused = fault = False
    saved = []
    message = ""
    refresh = True
    try:
        while not rt.stop:
            start = time.monotonic()
            ops = rt.commands()
            packet = ipc.read("pads")
            pads = bound(packet.get("devices", []))
            active = [p for p in pads if p]
            identity = (packet.get("generation"), [(p["id"], p["revision"]) for p in active])
            good = ipc.fresh(packet) and active and all(p["ready"] for p in active)
            if not cap.ended and ((generation is not None and generation != identity) or not good):
                if generation is not None and not fault:
                    cap.event("input_lost", tick)
                message = "输入中断，请检查手柄校准与绑定，松开使能后点继续"
                fault = True
                dual.reset()
            generation = identity
            for op in ops:
                if op in ("resume", "record") and good and any(p["enabled"] for p in active):
                    message = "请先松开两侧使能键，再点继续或开始录制"
                    continue
                if op == "pause":
                    paused = True
                    cap.event("pause", tick)
                    dual.reset()
                elif op == "resume" and good and not cap.ended:
                    fault = paused = False
                    cap.event("resume", tick)
                    dual.reset()
                    message = "松开使能再按住以继续"
                elif op == "reset" and not cap.writer:
                    previous, tick, events = reset()
                    settled = 0
                    refresh = True
                elif op == "record" and not cap.writer and good:
                    previous, tick, events = reset()
                    settled = 0
                    path = args.output / f"episode_{time.time_ns()}.hdf5"
                    cap.begin(
                        path,
                        args.fps,
                        dict(
                            mode="gamepad",
                            device=str(robot.data.joint_pos.torch.device),
                            limit_codes=LIMITS,
                            seed=args.seed,
                            fps=args.fps,
                            layout=args.layout,
                            randomized=args.randomized,
                            asset=str(args.usd),
                            prompt=args.prompt,
                            devices=[
                                {k: p[k] for k in ("id", "kind", "slot", "profile", "bias")} for p in active
                            ],
                            optical=str(args.optical) if args.optical else None,
                        ),
                    )
                    paused = fault = False
                    refresh = True
                    message = "已复位，松开使能后重新按住"
                elif op == "end" and cap.writer:
                    paused = cap.ended = True
                    cap.event("manual_end", tick)
                elif op in ("save", "discard") and cap.ended:
                    if op == "save":
                        if cap.writer.count < 2:
                            message = "帧数不足，请放弃本轮"
                            continue
                        cap.writer.metadata.update(success="placed" in events, result="manual_end")
                        saved.append(str(cap.writer.path))
                    cap.finish(op == "save")
                    paused = True
                    message = "已保存" if op == "save" else "本轮已放弃"
                    dual.reset()
            if rt.stop:
                break
            enabled = [bool(p and p["enabled"]) for p in pads]
            state = robot_state(joints())
            idle = not any(enabled) and settled >= round(0.5 * args.fps)
            if not any(enabled) and not fault and not paused:
                rt.warnings = []
                dual.released[:] = [True, True]
                dual.refs[:] = [None, None]
            mode = (
                "ended"
                if cap.ended
                else "input_lost"
                if fault
                else "paused"
                if paused
                else "holding"
                if idle
                else "recording"
                if cap.writer
                else "practice"
            )
            rt.status(
                mode,
                tick=tick,
                joints=state.tolist(),
                recording=bool(cap.writer),
                frames=cap.writer.count if cap.writer else 0,
                message=message,
                events=sorted(events),
                saved=saved,
            )
            if paused or fault or idle:
                if refresh or rt.review.products and start >= rt.review.next:
                    draw(env, sensors, args, advancing=False)
                    refresh = False
                else:
                    env.sim.render()
                time.sleep(0.02)
                continue
            images = draw(env, sensors, args)
            rendered = time.monotonic()
            refresh = False
            # An expensive render may span a release. Never apply a stale command.
            latest = ipc.read("pads")
            newest = bound(latest.get("devices", []))
            if (
                not ipc.fresh(latest)
                or identity != (latest.get("generation"), [(p["id"], p["revision"]) for p in newest if p])
                or not all(p["ready"] for p in newest if p)
            ):
                cap.event("input_lost", tick)
                message = "渲染期间输入中断，请检查校准与绑定后点继续"
                fault = True
                dual.reset()
                continue
            pads = newest
            enabled = [bool(p and p["enabled"]) for p in pads]
            applied, poses, rt.warnings = dual.command(state, previous, pads, dt)
            if ros:
                ros.send(tick, args.fps, JOINT_NAMES, joints(), images)
            diag = {
                "teleop/enabled": enabled,
                "teleop/input_grip": [p["grip"] if p else 0.0 for p in pads],
                "teleop/input_quat_xyzw": [p["quat"] if p else [0., 0., 0., 1.] for p in pads],
                "teleop/input_velocity": [p["velocity"] if p else [0., 0., 0.] for p in pads],
                "teleop/limit_code": dual.limits,
                "teleop/target_pose": poses,
                "teleop/gap": applied[[6, 13]],
                "teleop/real_timestamp": time.time(),
                "teleop/sim_timestamp": tick * dt,
                "cube_pos_m": local_cube(env)[0].cpu().numpy().copy(),
            }
            commanded = time.monotonic()
            env.step(torch.as_tensor(physical_targets(applied), dtype=torch.float32, device=env.device)[None])
            stepped = time.monotonic()
            if cap.writer:
                cap.writer.append(cap.writer.count, state, applied, applied, images, diag)
            tick += 1
            previous = applied
            for name, check in (("placed", placed(env, require_left=False)), ("dropped", dropped(env))):
                if check.item() and name not in events:
                    events.add(name)
                    cap.event(name, tick)
            cube = env.scene["cube"].data
            still = (
                robot.data.joint_vel.torch[0, ids].abs().max().item() < 0.003
                and cube.root_lin_vel_w.torch[0].norm().item() < 0.003
                and cube.root_ang_vel_w.torch[0].norm().item() < 0.02
            )
            settled = settled + 1 if still and not any(enabled) else 0
            for key, seconds in (("render", rendered - start), ("control", commanded - rendered),
                                 ("physics", stepped - commanded), ("post", time.monotonic() - stepped)):
                rt.timings[key] = round(0.9 * rt.timings.get(key, seconds * 1000) + 100 * seconds, 2)
            time.sleep(max(0.0, start + dt - time.monotonic()))
    finally:
        if cap.writer:
            cap.event("interrupted", tick)
            cap.writer.metadata.update(result="interrupted", success=False)
            cap.finish(cap.writer.count >= 2)
    return {"saved": saved}
