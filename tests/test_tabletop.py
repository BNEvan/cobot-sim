import unittest

import numpy as np

from cobot_sim.console import Start
from cobot_sim.policy import policy_context, scene_prompt
from cobot_sim.rollout import scene_profile
from cobot_sim.workbench import CUP_HEIGHT, DUCK_LAYOUT, LAYOUTS, POTATO_LAYOUT, PROP_PAIRS, PROPS, TABLE_CENTER_M


class Tabletop(unittest.TestCase):
    def test_layout_and_prompt_round_trip(self):
        for layout, metric in [(POTATO_LAYOUT, "potato_in_plate"), (DUCK_LAYOUT, "duck_in_cup")]:
            with self.subTest(layout=layout):
                for mode in ("gamepad", "keyboard", "script", "policy"):
                    cmd = Start(mode=mode, layout=layout).command("test", "runs/test")
                    self.assertEqual(cmd[cmd.index("--layout") + 1], layout)
                    self.assertEqual(cmd[cmd.index("--prompt") + 1], scene_prompt(layout))
                recorded = {"layout": layout}
                self.assertEqual(scene_profile("replay", recorded=recorded, manual_replay=True),
                                 (layout, "gamepad"))
                self.assertEqual(scene_profile("policy", layout), (layout, "policy_ready"))
                context = policy_context("external", layout=layout)
                self.assertEqual(context["success_metric"], metric)
                self.assertIn(PROP_PAIRS[layout].item.lower(), context["prompt"])
                self.assertGreater(LAYOUTS[layout][0][1], LAYOUTS[layout][1][1])

    def test_prop_geometry_and_colliders(self):
        from pxr import Usd, UsdGeom, UsdPhysics

        for pair in PROP_PAIRS.values():
            for name in (pair.item, pair.container):
                stage = Usd.Stage.Open(str(PROPS / f"{name.lower()}.usd"))
                root = stage.GetDefaultPrim()
                self.assertEqual(root.GetName(), name)
                self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1)
                mesh = root.GetChild("Surface")
                if name == "Duck":
                    from cobot_sim.duck_grip import RUBBER
                    self.assertFalse(mesh.HasAPI(UsdPhysics.CollisionAPI))
                    patches = [p for p in root.GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI)]
                    self.assertEqual(len(patches), 6)
                    for patch in patches:
                        self.assertEqual(UsdPhysics.MeshCollisionAPI(patch).GetApproximationAttr().Get(), "convexHull")
                        radius = patch.GetAttribute("physxCollision:minTorsionalPatchRadius").Get()
                        self.assertAlmostEqual(radius, RUBBER["min_patch_radius"])
                        self.assertEqual(patch.GetRelationship("material:binding:physics").GetTargets(),
                                         [root.GetChild("SurfaceMaterial").GetPath()])
                    mat = root.GetChild("SurfaceMaterial")
                    self.assertEqual(mat.GetAttribute("physxMaterial:compliantContactStiffness").Get(),
                                     RUBBER["stiffness"])
                    self.assertAlmostEqual(UsdPhysics.MaterialAPI(mat).GetDynamicFrictionAttr().Get(),
                                           RUBBER["dynamic_friction"])
                else:
                    self.assertTrue(mesh.HasAPI(UsdPhysics.CollisionAPI))
                    collider = UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get()
                points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
                self.assertTrue(np.isfinite(points).all())
                if name == pair.item:
                    self.assertTrue(root.HasAPI(UsdPhysics.RigidBodyAPI))
                    if name != "Duck":
                        self.assertEqual(collider, "convexHull")
                    self.assertAlmostEqual(points[:, 2].min(), -pair.half_height)
                    self.assertAlmostEqual(points[:, 2].max(), pair.half_height)
                    self.assertLess(np.linalg.norm(points[:, :2], axis=1).max(), pair.inner_radius)
                    if name == "Potato":
                        np.testing.assert_allclose(np.ptp(points, axis=0), [.09, .063, .05])
                else:
                    self.assertFalse(root.HasAPI(UsdPhysics.RigidBodyAPI))
                    self.assertEqual(collider, "none")
                    radius = np.linalg.norm(points[:, :2], axis=1)
                    if name == "Cup":
                        self.assertAlmostEqual(points[:, 2].max(), CUP_HEIGHT)
                        self.assertAlmostEqual(radius.min(), .010)
                        # Neither the underside nor the mouth may be capped across the bore.
                        faces = np.asarray(UsdGeom.Mesh(mesh).GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                        centroids = points[faces, :2].mean(axis=1)
                        self.assertGreater(np.linalg.norm(centroids, axis=1).min(), .0099)
                    else:
                        self.assertAlmostEqual(points[radius < 1e-6, 2].max(), pair.floor)
                        self.assertGreater(points[:, 2].max(), pair.floor + .015)

    def test_standalone_duck_scene(self):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(PROPS / "duck_cup_scene.usd"))
        self.assertFalse(stage.GetCompositionErrors())
        self.assertFalse(stage.GetRootLayer().GetExternalReferences())
        bounds = UsdGeom.BBoxCache(0, ["default"])
        for name, xy in zip(("Duck", "Cup"), LAYOUTS[DUCK_LAYOUT], strict=True):
            prim = stage.GetPrimAtPath("/World/" + name)
            np.testing.assert_allclose(UsdGeom.Xformable(prim).GetLocalTransformation().ExtractTranslation()[:2], xy)
            self.assertAlmostEqual(bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetMin()[2], TABLE_CENTER_M[2])
        for camera in ("Side", "Above"):
            self.assertTrue(UsdGeom.Camera.Get(stage, "/World/" + camera))
