from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cobot_sim.duck_cup import moving_cup
from cobot_sim.duck_grip import grip_metrics, grip_failure
from cobot_sim.duck_scenes import grasp_plan, horizontal_scene, inside, sample
from cobot_sim.workbench import TABLE_CENTER_M, TABLE_SIZE_M


class DuckCollection(unittest.TestCase):
    def test_horizontal_preview_ignores_saved_wrist(self):
        old = dict(yaw=1.3, wrist_yaw=1.3, grasp="head_tail")
        self.assertEqual(horizontal_scene(old), dict(yaw=1.3, grasp_reference="table_edge", grasp="body"))

    def test_table_edge_is_a_preference_and_allows_tilt(self):
        from cobot_sim.bimanual import DOWN
        from cobot_sim.duck_grip import table_edge_error
        tilted = Rotation.from_euler("y", .25) * DOWN
        self.assertAlmostEqual(table_edge_error(tilted, .2, .17)[0], 0.)
        rotated = Rotation.from_euler("z", .03) * DOWN
        # A little yaw to relieve wrist rotation may cost less than exact alignment.
        self.assertLess(np.linalg.norm(table_edge_error(rotated, .1, .02)),
                        np.linalg.norm(table_edge_error(DOWN, .3, .02)))

    def test_grip_metrics_use_tool_frame_until_release(self):
        from types import SimpleNamespace
        from cobot_sim.bimanual import DOWN
        # Rotate the whole tool about Y with the duck rigidly following it.
        def fk(q):
            return q[:3], Rotation.from_euler("y", q[3]) * DOWN, None
        arm = SimpleNamespace(fk=fk)
        phases = ["grip", "lift", "open", "lower", "release", "release"]
        q = np.zeros((6, 7))
        q[:, 0] = np.linspace(0., .25, 6)
        q[:, 3] = np.linspace(0., .3, 6)
        poses = np.array([np.r_[p + r.apply([.01, .01, 0.]), r.as_quat()]
                          for p, r, _ in map(fk, q)])
        poses[-1, 2] -= .1
        measure = lambda: grip_metrics(arm, q, poses, phases)
        self.assertIsNone(grip_failure(measure()))
        poses[2, 0] += .003
        self.assertEqual(grip_failure(measure()), "duck_max_slip_mm")
        poses[2, 0] -= .003
        poses[2, 3:] = (Rotation.from_quat(poses[2, 3:]) * Rotation.from_euler("x", .1)).as_quat()
        self.assertEqual(grip_failure(measure()), "duck_max_twist_deg")

    def test_sampling_quotas_and_repeatability(self):
        scenes = []
        for index in range(50):
            scene = sample(index, 1000 + index, scenes)
            self.assertIsNotNone(scene)
            self.assertEqual(sample(index, 1000 + index, scenes), scene)
            positions = np.array([scene["duck"], scene["cup"]])
            margin = np.array(TABLE_SIZE_M) / 2 - abs(positions - TABLE_CENTER_M[:2])
            self.assertTrue((margin >= [[.082], [.096]]).all())
            jitter = (scene["yaw"] + np.pi/4) % (np.pi/2) - np.pi/4
            self.assertLessEqual(abs(jitter), np.pi / 6)
            self.assertEqual(scene["grasp_reference"], "table_edge")
            self.assertNotIn("wrist_yaw", scene)
            self.assertEqual(abs(np.cos(scene["yaw"])) > np.sqrt(.5), scene["grasp"] == "head_tail")
            self.assertGreaterEqual(np.linalg.norm(positions[0] - positions[1]), .143)
            scenes.append(scene)
        self.assertEqual(sum(s["paired"] for s in scenes), 20)
        self.assertEqual(Counter(s["kind"] for s in scenes if s["grasp"] == "body"),
                         dict(near=8, far=7, cross=5, diagonal=3, middle=2))
        headings = Counter(round(s["yaw"] / (np.pi/2)) % 4 for s in scenes)
        self.assertEqual(sorted(headings.values()), [12, 12, 13, 13])
        for arm in (0, 1):
            self.assertEqual(Counter(s["kind"] for s in scenes if s["arm"] == arm),
                             dict(near=8, far=7, cross=5, diagonal=3, middle=2))

    def test_resume_balances_legacy_grasps(self):
        scenes = []
        for i in range(50):
            scene = sample(i, 2000 + i, scenes)
            if i < 16:
                scene.pop("grasp")
                scene.pop("grasp_reference")
                scene["yaw"] = 0.
            else:
                retry = grasp_plan(i, 3000 + i, scenes)
                self.assertEqual(scene["grasp"], retry["grasp"])
            scenes.append(scene)
        self.assertEqual(sum(s.get("grasp") == "body" for s in scenes), 25)

    def test_second_block_is_balanced_and_has_distinct_positions(self):
        scenes = []
        for seed in range(20261208, 20261508):
            scene = sample(len(scenes), seed, scenes)
            if scene is not None:
                scenes.append(scene)
            if len(scenes) == 100:
                break
        self.assertEqual(len(scenes), 100)
        self.assertEqual(sum(s["paired"] for s in scenes), 40)
        self.assertEqual(sum(s["grasp"] == "body" for s in scenes), 50)
        self.assertEqual(len({(*s["duck"], *s["cup"]) for s in scenes}), 100)
        headings = Counter(round(s["yaw"] / (np.pi/2)) % 4 for s in scenes)
        self.assertEqual(sorted(headings.values()), [25] * 4)

    def test_containment_uses_moving_cup_frame_and_taper(self):
        hull = np.array([[.02, 0, -.02], [-.02, 0, -.02], [0, 0, .02]])
        rotation = Rotation.from_euler("x", .09)
        cup = np.r_[.6, -.01, .757, rotation.as_quat()]

        def place(x, z):
            duck = np.r_[cup[:3] + rotation.apply([x, 0, z]), rotation.as_quat()]
            return inside(duck, cup, hull)

        self.assertTrue(place(0, .024))
        self.assertFalse(place(.017, .024))
        self.assertFalse(place(0, .12))
        self.assertFalse(place(0, .018))

    def test_only_drain_allows_table_contact(self):
        cup = np.array([0., 0., 0., 0., 0., 0., 1.])
        hull = np.array([[.003, 0, .0002], [.021, 0, .005], [0, 0, .05]])
        self.assertTrue(inside(cup, cup, hull))
        hull[0, 0] = .013
        self.assertFalse(inside(cup, cup, hull))
        hull[0] = [.003, 0, -.0001]
        self.assertFalse(inside(cup, cup, hull))

    def test_dynamic_cup_has_open_center(self):
        from pxr import Usd, UsdGeom, UsdPhysics
        with TemporaryDirectory() as tmp:
            stage = Usd.Stage.Open(moving_cup(Path(tmp) / "cup.usd"))
            cup = stage.GetDefaultPrim()
            self.assertTrue(cup.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(cup.GetChild("Surface").HasAPI(UsdPhysics.CollisionAPI))
            colliders = [p for p in cup.GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI)]
            self.assertEqual(len(colliders), 48)
            for prim in colliders:
                self.assertEqual(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get(), "convexHull")
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                radial = points[:, :2].mean(axis=0)
                minimum = .027 if prim.GetName().startswith("Wall") else .009
                self.assertTrue((points[:, :2] @ (radial / np.linalg.norm(radial)) > minimum).all())
