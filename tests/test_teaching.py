import struct
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from cobot_sim import gamesir, ipc
from cobot_sim.bimanual import DualIK
from cobot_sim.export import dataset_description
from cobot_sim.pads import Mahony, Pad, bound
from cobot_sim.policy import CAMERAS
from cobot_sim.preview import Frames, get
from cobot_sim.recording import replay_frames
from cobot_sim.session import Capture
from tools.check_teaching import check


def fixture(path):
    cap = Capture()
    cap.begin(path, 30, {"mode": "gamepad", "synthetic": True, "prompt": "Test only"})
    rgb = {name: np.zeros((48, 64, 3), dtype=np.uint8) for name in CAMERAS}
    for i in range(1830):
        q = np.zeros(14, dtype=np.float32)
        q[0] = 0.1 * np.sin(i / 150.0)
        if i == 800:
            cap.event("pause", i)
            cap.event("resume", i)
        cap.writer.append(i, q, q, q, rgb, {"teleop/real_timestamp": i / 30 + 10 * (i >= 800)})
    cap.finish(True)


class Teaching(unittest.TestCase):
    def test_input_report_excludes_regrip_and_disabled_trigger(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.hdf5"
            cap = Capture()
            cap.begin(path, 30, dict(devices=[dict(kind="g7")], prompt="Test only", limit_codes={6: "table"}))
            rgb = {name: np.zeros((48, 64, 3), dtype=np.uint8) for name in CAMERAS}
            q = np.zeros(14)
            for i, deg in enumerate([0, 15, 90, 100, 120]):
                a = np.deg2rad(deg / 2)
                cap.writer.append(i, q, q, q, rgb, {
                    "teleop/real_timestamp": i / 30,
                    "teleop/enabled": [i != 2, False],
                    "teleop/limit_code": [6 if i == 1 else 0, 0],
                    "teleop/input_grip": [1.0 if i == 2 else i / 8, 0.0],
                    "teleop/input_quat_xyzw": [[0, 0, np.sin(a), np.cos(a)], [0, 0, 0, 1]],
                })
            cap.finish(True)
            report = check(path)
            self.assertAlmostEqual(report["left"]["max_input_turn_deg"], 20)
            self.assertEqual(report["left"]["trigger_range"], [0., 0.5])
            self.assertEqual(report["left"]["limits"], [dict(code=6, frames=1, reason="table")])
            self.assertEqual(report["right"]["max_input_turn_deg"], 0)

    def test_gravity_correction_cannot_drive_yaw(self):
        f = Mahony()
        f.step(0, [0., 0., 0.], [0., 0., 1.])
        f.integral[:] = [0, 0, 0.008]
        for i in range(1, 1001):
            f.step(i / 100, [0, 0, 0.002], [0, 0, 1])
        self.assertLess(f.q.magnitude(), 1e-6)
        for i in range(1001, 1101):
            f.step(i / 100, [0, 0, np.pi / 2], [0, 0, 1])
        self.assertAlmostEqual(f.q.magnitude(), np.pi / 2)

    def test_devices(self):
        for kind in ("xbox", "joyL", "joyR", "g7"):
            pad = Pad("unit", kind)
            pad.raw = dict.fromkeys(("x", "y", "rx", "ry", "lt", "rt"), 0.0)
            pad.calibrate("center")
            for sign in (-1, 1):
                pad.raw = dict.fromkeys(pad.raw, float(sign))
                pad.state(0)
            pad.calibrate("range")
            if pad.motion:
                pad.calibrate("bias")
                for i in range(351):
                    pad.motion_sample(i / 60, [0.001, 0, 0], [0, 0, 1], i / 60)
                pad.calibrate("zero")
                np.testing.assert_allclose(pad.filter.bias, [0.001, 0, 0], atol=1e-9)
            pad.slot = "single"
            self.assertFalse(pad.state(5.84)["enabled"])
            pad.keys.add(pad.profile["keys"]["enable"])
            self.assertTrue(pad.state(5.85)["enabled"])
            if pad.motion:
                self.assertFalse(pad.state(6.2)["enabled"])
            if kind == "xbox":
                pad.keys.add("WEST")
                self.assertIsNone(bound([pad.state(6.21)])[0])
                self.assertFalse(pad.state(6.22)["enabled"])

    def test_usb(self):
        data = bytearray(64)
        data[0], data[3], data[4], data[13], data[57] = 16, 60, 224, 255, 8
        struct.pack_into("<6h", data, 17, -2, 4, 5, 6, 8100, -99)
        d = gamesir.decode(data)
        self.assertEqual(d["raw"], [-2, 4, 5, 6, 8100, -99])
        self.assertEqual(d["axes"]["rt"], 1.0)
        self.assertIn("L4", d["buttons"])
        self.assertIsNone(gamesir.decode(data[:35]))

    def test_buffers(self):
        with tempfile.TemporaryDirectory() as d:
            old = ipc.ROOT
            try:
                ipc.ROOT = Path(d)
                b = Frames()
                for i in range(20):
                    b.put("cam_side", np.full((24, 32, 3), i, dtype=np.uint8))
                    self.assertTrue((get("cam_side")[1] == i).all())
                    b.close()
                    self.assertIsNone(get("cam_side"))
            finally:
                ipc.ROOT = old

    def test_long(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "long.hdf5"
            fixture(path)
            self.assertEqual(dataset_description([path], None)[0], 30)
            _, ts, q, v = replay_frames(path)
            self.assertGreater(ts[-1], 60)
            self.assertTrue(v.all())
            with h5py.File(path) as f:
                np.testing.assert_array_equal(q, f["action"][:])
                self.assertGreater(np.diff(f["rollout/teleop/real_timestamp"][:]).max(), 10)

    @unittest.skipUnless(Path("build/cobot.urdf").exists(), "requires generated URDF")
    def test_dual(self):
        ik = DualIK("build/cobot.urdf")
        q = np.concatenate([np.r_[arm.ready, 0.08] for arm in ik.arms])
        pad = dict(
            enabled=False,
            quat=[0, 0, 0, 1],
            imu=False,
            kind="xbox",
            grip=0.0,
            velocity=[0.06, 0.0, 0.0],
            rotation=[0.0, 0.0, 0.0],
            gain=1.0,
        )
        pads = [pad, pad]
        ik.command(q, q, pads, 1 / 30)
        pad["enabled"] = True
        for _ in range(18):
            q, poses, w = ik.command(q, q, pads, 1 / 30)
        self.assertTrue((poses[:, 0] > 0.52).all(), w)
        self.assertTrue((poses[:, 2] > 0.85).all())
        hold = ik.command(q, q, [None, None], 1 / 30)[0]
        np.testing.assert_array_equal(hold, q)
        pad["velocity"] = [0, 0, -0.12]
        for _ in range(80):
            q, poses, w = ik.command(q, q, pads, 1 / 30)
        self.assertTrue((poses[:, 2] > 0.772).all())
        self.assertTrue(w)
        self.assertEqual(ik.limits, [6, 6])
        self.assertIn("接近桌面", w[0])
        before = q.copy()
        pad["grip"] = 1.0
        q, _, _ = ik.command(q, q, pads, 1 / 30)
        np.testing.assert_array_equal(q.reshape(2, 7)[:, :6], before.reshape(2, 7)[:, :6])
        self.assertLess(q[6], before[6])
        pad["velocity"] = [0., 0., .12]
        q, raised, _ = ik.command(q, q, pads, 1 / 30)
        self.assertTrue((raised[:, 2] > poses[:, 2]).all())
        self.assertEqual(ik.limits, [0, 0])

    @unittest.skipUnless(Path("build/cobot.urdf").exists(), "requires generated URDF")
    def test_limits_distinguish_wrist_workspace_and_clearance(self):
        from scipy.spatial.transform import Rotation
        arm = DualIK("build/cobot.urdf").arms[0]
        point, ori, _ = arm.fk(arm.ready)
        other = np.array([.5, -.22, .87])
        tilted = Rotation.from_euler("x", 55, degrees=True) * ori
        self.assertEqual(arm.limit(point, tilted, .08, other), 4)
        self.assertEqual(arm.limit(point, ori, .08, point), 5)
        self.assertEqual(arm.limit(point + [.3, 0, 0], ori, .08, other), 1)
        joints = arm.ready.copy()
        joints[4] = arm.hi[4]
        self.assertEqual(arm.evaluate(joints, point, ori, point, tilted, .08, other), 15)
        self.assertEqual(arm.evaluate(arm.ready, point, ori, point, tilted, .08, other), 8)
