import json
import tempfile
import unittest
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

from cobot_sim.calibration import (
    ET,
    MOUNTS,
    corners,
    detect,
    extract,
    mount_pose,
    pose,
    solve,
    validate,
)


class Calibration(unittest.TestCase):
    def test_extract_requires_matching_intrinsics_and_keeps_source_times(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, template = root / "samples.h5", root / "template.json"
            cam = dict(resolution=[80, 60], K=[60, 0, 40, 0, 62, 30, 0, 0, 1])
            template.write_text(json.dumps({"cameras": {name: cam for name in MOUNTS}}))
            with h5py.File(src, "w") as f:
                f["observations/qpos"] = np.zeros((6, 14))
                f["rollout/sample_timestamp"] = np.arange(6, dtype=float)
                f["rollout/topic_timestamp/camera_high"] = np.arange(6) + .02
                f["rollout/valid_mask/qpos"] = [False] + [True] * 5
                for name in MOUNTS:
                    f["observations/images/" + name] = np.zeros((6, 30, 40, 3), np.uint8)
            with self.assertRaisesRegex(ValueError, "intrinsics"):
                extract(src, template, root, 1)
            extract(src, template, root, 1, resize_intrinsics=True)
            data = json.loads((root / "samples.json").read_text())["cameras"]["cam_high"]
            self.assertEqual(data["K"], [30, 0, 20, 0, 31, 15, 0, 0, 1])
            self.assertEqual(data["resolution"], [40, 30])
            self.assertEqual(len(data["frames"]), 5)
            self.assertTrue(data["frames"][-1]["holdout"])
            self.assertEqual(data["frames"][0]["topic_timestamp"]["camera_high"], 1.02)
            cam["resolution"] = [80, 50]
            template.write_text(json.dumps({"cameras": {name: cam for name in MOUNTS}}))
            with self.assertRaisesRegex(ValueError, "intrinsics"):
                extract(src, template, root, 1, resize_intrinsics=True)

    def test_holdout(self):
        rng = np.random.default_rng(1)
        optical = pose(R.from_rotvec([0.2, 0.3, -0.4]).as_matrix(), [0.03, 0.1, 0.07])
        board = pose(np.eye(3), [0.5, 0, 0.78])
        samples = []
        for i in range(22):
            obs = pose(R.from_rotvec(rng.uniform(-0.5, 0.5, 3)).as_matrix(), [0.02, 0.07, 0.5 + i * 0.01])
            mount = board @ np.linalg.inv(obs) @ np.linalg.inv(optical)
            samples.append((mount, obs))
        sol = solve(samples[:-1], board, False)
        np.testing.assert_allclose(sol, optical, atol=1e-6)
        np.testing.assert_allclose(solve(samples[:1], board, True), optical, atol=1e-6)
        k = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1.0]])
        points = corners(dict(cols=4, rows=3, size_m=0.03, gap_m=0.01), 1)
        px = cv2.projectPoints(points, cv2.Rodrigues(obs[:3, :3])[0], obs[:3, 3], k, None)[0].reshape(-1, 2)
        metric = validate(mount, sol, board, obs, points, px, k)
        self.assertLess(max(metric["pixel_errors"]), 0.001)
        self.assertLess(metric["translation_mm"], 0.001)
        with self.assertRaises(ValueError):
            solve(samples[:1] * 10, board, False)

    def test_detect(self):
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        img = np.full((480, 640), 255, np.uint8)
        for i in range(6):
            x, y = 80 + i % 3 * 150, 100 + i // 3 * 150
            img[y : y + 100, x : x + 100] = cv2.aruco.generateImageMarker(d, i, 100)
        k = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1.0]])
        o, obj, pixels = detect(img, dict(cols=3, rows=2, size_m=0.1, gap_m=0.05), k)
        self.assertEqual(len(obj), 24)
        self.assertAlmostEqual(o[2, 3], 0.6, delta=0.005)

    @unittest.skipUnless(Path("build/cobot.urdf").exists(), "requires URDF")
    def test_mounts(self):
        root = ET.parse("build/cobot.urdf").getroot()
        for mount in MOUNTS.values():
            self.assertTrue(np.isfinite(mount_pose(root, mount, np.zeros(14))).all())
