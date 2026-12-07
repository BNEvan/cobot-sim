"""Console telemetry for RSL-RL. Project only the selected environment, without RTX."""

import json
import time

from . import ipc


def monitor(runner, env, args):
    from .task import goal_position, local_cube

    ipc.setup()
    base = env.unwrapped
    original_step, original_log = env.step, runner.logger.log
    status = dict(state="running", history=[], observe=args.observe)
    last = 0
    if args.observe >= 0:
        robot = base.scene["robot"]
        ids = robot.find_bodies(["fl_base_link"] + [f"fl_link{i}" for i in range(1, 7)], preserve_order=True)[
            0
        ]

    def refresh():
        nonlocal last
        if time.monotonic() - last < 0.12:
            return
        last = time.monotonic()
        if args.observe >= 0:
            i = args.observe
            origin = base.scene.env_origins[i].to(base.device)
            status.update(
                links=(robot.data.body_pos_w.torch[i, ids].to(base.device) - origin).tolist(),
                cube=local_cube(base)[i].tolist(),
                goal=goal_position(base),
            )
        ipc.publish(args.channel, dict(status, time=last))

    def poll():
        while True:
            for command in ipc.drain(args.channel):
                if command["op"] == "stop":
                    raise InterruptedError
                if command["op"] in ("pause", "resume"):
                    status["state"] = "paused" if command["op"] == "pause" else "running"
            refresh()
            if status["state"] != "paused":
                break
            time.sleep(0.08)

    def step(action):
        if args.evaluate:
            poll()
        elif args.observe >= 0:
            refresh()
        return original_step(action)

    def log(**row):
        original_log(**row)
        rewards = runner.logger.rewbuffer
        point = dict(
            iteration=row["it"],
            reward=sum(rewards) / len(rewards) if rewards else None,
            loss={k: float(v) for k, v in row["loss_dict"].items()},
            lr=float(row["learning_rate"]),
        )
        point["reward"] = float(point["reward"]) if rewards else None
        status["history"] = status["history"][-199:] + [point]
        with (args.output / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(point) + "\n")
        poll()

    runner.logger.log = log
    env.step = step
