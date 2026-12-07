"""Cycle the five real review render products in an isolated Isaac process."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--mixed", action="store_true", help="Also test per-camera recording, rates and sizes")
    parser.add_argument("--active", action="store_true", help="Advance physics with synthetic input during mixed test")
    args = parser.parse_args()
    if args.active and not args.mixed:
        parser.error("--active requires --mixed")
    if args.cycles < 1:
        parser.error("cycles must be positive")
    base = Path("build/diagnostics")
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="rtx-", dir=base))
    print(out, flush=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="cobot-rtx-") as ipc_dir:
        os.environ["COBOT_IPC"] = ipc_dir
        from cobot_sim import ipc
        from cobot_sim.workbench import workbench_args
        from cobot_sim.preview import CAMERAS, REVIEW_CAMERAS, get, gpu

        assert ipc.ROOT == Path(ipc_dir)
        cmd = [sys.executable, "-m", "cobot_sim.rollout", "teleop", "--input", "gamepad",
               "--no-gui", "--device", args.device, "--channel", "bench", "--output", str(out),
               "--usd", "build/usd/cobot.usd", *workbench_args()]
        with (out / "sim.log").open("w") as log:
            sim = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            encoder = subprocess.Popen([sys.executable, "-m", "cobot_sim.preview"], stdout=log,
                                       stderr=subprocess.STDOUT)
            def wait_for(check, timeout=15):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    state = ipc.read("bench")
                    if sim.poll() is not None or encoder.poll() is not None:
                        raise RuntimeError("Process exited. Check " + str(out / "sim.log"))
                    if state.get("warnings"):
                        raise RuntimeError(state["warnings"])
                    if check(state):
                        return
                    time.sleep(0.05)
                raise TimeoutError(state)

            def memory():
                value = gpu()["free"]
                if value < 1024:
                    raise RuntimeError("Insufficient free VRAM")
                return value

            try:
                wait_for(lambda s: (ipc.ROOT / "three.jpg").is_file(), 180)
                rows = []
                report = {"device": args.device, "baseline_free_mib": memory(), "cycles": rows}
                for i in range(args.cycles):
                    ipc.send("bench", op="review", on=True, width=320, hz=5, record=False)
                    wait_for(lambda s: s.get("review") and (ipc.ROOT / "six.jpg").is_file())
                    for name in REVIEW_CAMERAS:
                        image = get(name)[1]
                        assert image.shape == (240, 320, 3) and image.std() > 1, name
                    opened = memory()
                    ipc.send("bench", op="review", on=False, width=320, hz=5, record=False)
                    wait_for(lambda s: not s.get("review") and not (ipc.ROOT / "six.jpg").exists()
                             and {p.stem for p in ipc.ROOT.glob("*.rgb")} == set(CAMERAS))
                    time.sleep(0.35)
                    rows.append(dict(cycle=i+1, on_free_mib=opened, off_free_mib=memory()))
                    print(rows[-1], flush=True)
                    (out / "report.json").write_text(json.dumps(report, indent=2))
                if args.mixed:
                    import h5py
                    import numpy as np

                    slow, fast, preview = REVIEW_CAMERAS[:3]
                    options = {
                        slow: dict(width=640, hz=2, record=True),
                        fast: dict(width=320, hz=8, record=True),
                        preview: dict(width=320, hz=4, record=False),
                    }
                    ipc.send("bench", op="review", on=True, width=320, hz=5, record=False, cameras=options)
                    wait_for(lambda s: s.get("review_settings") == options and
                             all((ipc.ROOT / (name + ".jpg")).is_file() for name in options))
                    assert not (ipc.ROOT / "six.jpg").exists()
                    assert {p.stem for p in ipc.ROOT.glob("*.rgb")} == set(CAMERAS) | set(options)
                    if args.active:
                        pad = dict(id="bench", kind="xbox", slot="left", revision=0, profile={"synthetic": True},
                                   ready=True, bias=[0.] * 3, enabled=False, velocity=[.002, 0., 0.],
                                   quat=[0., 0., 0., 1.], imu=False, rotation=[0.] * 3, gain=1., grip=0., clutch=0)

                        def advance(duration):
                            until = time.monotonic() + duration
                            while time.monotonic() < until:
                                ipc.publish("pads", dict(generation="bench", time=time.monotonic(), devices=[pad]))
                                time.sleep(.01)

                        advance(.3)
                        ipc.send("bench", op="resume")
                        advance(.6)
                        pad.update(enabled=True, clutch=1)
                        advance(5)
                        state = ipc.read("bench")
                        assert state["state"] == "practice", state
                        report["active_fps"] = state["fps"]
                        report["active_hz"] = state["review_hz"]
                        print("active", state["fps"], state["review_hz"], state["timing_ms"], flush=True)
                    else:
                        time.sleep(4)
                    ipc.send("bench", op="review", on=False, width=320, hz=5, record=False)
                    wait_for(lambda s: not s.get("review") and
                             {p.stem for p in ipc.ROOT.glob("*.jpg")} == set(CAMERAS) | {"three"})
                    report["mixed"] = {}
                    with h5py.File(next(out.glob("reviews_*.h5"))) as f:
                        assert set(f) == {slow, fast}
                        for name in (slow, fast):
                            images, t = f[name + "/rgb"], f[name + "/time"][:]
                            width = options[name]["width"]
                            assert images.shape == (len(t), width * 3 // 4, width, 3)
                            assert len(t) >= 4 and np.all(np.diff(t) > 0)
                            assert images[-1].std() > 1
                            report["mixed"][name] = dict(shape=list(images.shape),
                                effective_hz=float((len(t) - 1) / (t[-1] - t[0])), **options[name])
                        assert len(f[fast + "/time"]) > 2 * len(f[slow + "/time"])
                    print(report["mixed"], flush=True)
                    (out / "report.json").write_text(json.dumps(report, indent=2))
            finally:
                if sim.poll() is None:
                    ipc.send("bench", op="stop")
                    try:
                        sim.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        sim.terminate()
                        sim.wait(timeout=15)
                encoder.terminate()
                encoder.wait(timeout=5)
            if sim.returncode:
                raise RuntimeError(f"Isaac exited {sim.returncode}")


if __name__ == "__main__":
    main()
