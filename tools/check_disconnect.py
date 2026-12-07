"""Exercise real Isaac physics with two synthetic pads in an isolated IPC directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from scipy.spatial.transform import Rotation


def exercise(ipc, sim, mixed):
    pads = [
        dict(id="synthetic-" + slot, kind="g7" if mixed and not i else "xbox",
             slot=slot, revision=0, profile={"synthetic": True}, bias=[0.] * 3, ready=True,
             enabled=False, velocity=[.02 * (1 - 2 * i), 0., 0.], quat=[0., 0., 0., 1.],
             imu=mixed and not i, rotation=[0., 0., .1], gain=1., grip=0., clutch=0)
        for i, slot in enumerate(("left", "right"))
    ]

    def publish():
        ipc.publish("pads", dict(generation="test", time=time.monotonic(), devices=pads))

    def wait(cond, timeout=10, send=True):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            if sim.poll() is not None:
                raise RuntimeError("Isaac exited early, see sim.log")
            if send:
                publish()
            state = ipc.read("bench")
            if state and cond(state):
                return state
            time.sleep(.01)
        raise TimeoutError(state)

    wait(lambda s: s["state"] == "holding", 90)
    ipc.send("bench", op="record")
    wait(lambda s: s["recording"] and s["frames"] >= 10)
    for p in pads:
        p.update(enabled=True, clutch=1)
    wait(lambda s: s["frames"] >= 21)
    pads[0].update(grip=.6, quat=Rotation.from_euler("x", 6, degrees=True).as_quat().tolist())
    wait(lambda s: s["frames"] >= 35)
    lost = wait(lambda s: s["state"] == "input_lost", send=False)
    # Restore the stream with both enables still held and a very different pose.
    pads[0]["quat"] = Rotation.from_euler("y", 65, degrees=True).as_quat().tolist()
    publish()
    ipc.send("bench", op="resume")
    later = wait(lambda s: s["time"] > lost["time"] + .5)
    assert later["state"] == "input_lost" and later["frames"] == lost["frames"]
    assert later["joints"] == lost["joints"]
    for p in pads:
        p["enabled"] = False
    publish()
    ipc.send("bench", op="resume")
    # Settling after resume can consume a variable number of recorded frames.
    # Establish the new clutch with the trigger released before closing it.
    held = wait(lambda s: s["state"] == "holding")
    pads[1].update(enabled=True, clutch=2)
    wait(lambda s: s["frames"] > held["frames"] + 6)
    pads[1]["grip"] = 1.
    wait(lambda s: s["frames"] > held["frames"] + 32)
    pads[1]["enabled"] = False
    wait(lambda s: s["state"] == "holding")
    ipc.send("bench", op="end")
    wait(lambda s: s["state"] == "ended")
    ipc.send("bench", op="save")
    return Path(wait(lambda s: s["saved"])["saved"][-1])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mixed", action="store_true", help="Simulate G7 Pro + Xbox instead of dual Xbox")
    cli.add_argument("--optical", type=Path, help="Test a calibrated optical profile in Isaac")
    cli.add_argument("--device", default="cpu", choices=["cpu", "cuda:0"])
    args = cli.parse_args()
    base = Path("build/diagnostics")
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="disconnect-", dir=base))
    print(out, flush=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="cobot-disconnect-") as root:
        os.environ["COBOT_IPC"] = root
        from cobot_sim import ipc
        from cobot_sim.workbench import workbench_args
        from tools.check_teaching import check

        if ipc.ROOT != Path(root):
            raise RuntimeError("IPC is not isolated")
        cmd = [sys.executable, "-m", "cobot_sim.rollout", "teleop", "--input", "gamepad",
               "--no-gui", "--device", args.device, "--channel", "bench", "--output", str(out),
               "--usd", "build/usd/cobot.usd", *workbench_args()]
        if args.optical:
            cmd.extend(["--optical", str(args.optical)])
        with (out / "sim.log").open("w") as log:
            sim = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                path = exercise(ipc, sim, args.mixed)
            finally:
                if sim.poll() is None:
                    ipc.send("bench", op="stop")
                    try:
                        sim.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        sim.terminate()
                        sim.wait(timeout=15)
        if sim.returncode:
            raise RuntimeError(f"Isaac exited with code {sim.returncode}")
        report = dict(check(path), synthetic=True)
        (out / "validation.json").write_text(json.dumps(report, indent=2))
        # This fixture deliberately moves both arms. A frozen RTX scene can
        # still produce unique frames from sampling noise and valid timestamps.
        for camera, delta in report["image_change"].items():
            minimum = 1.0 if camera == "cam_high" else 3.0
            if delta < minimum:
                raise RuntimeError(f"{camera} did not follow the arms: tile change {delta:.2f} < {minimum}")
        assert [e["name"] for e in report["events"]] == ["input_lost", "resume", "manual_end"]
        assert report["both_enabled"] > 0 and report["right"]["enabled"] > report["left"]["enabled"]
        assert report["right"]["gap_mm"][0] < 1.
        for side in ("left", "right"):
            assert report[side]["off_target_changes"] == 0
            assert report[side]["first_step_rad"] < .01
        print("PASS", report["devices"], report["frames"], "frames")


if __name__ == "__main__":
    main()
