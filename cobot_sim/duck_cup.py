"""Build the movable cup from the original artwork with an open compound collider."""
from pathlib import Path

import numpy as np

from .workbench import PROPS

# Thin polypropylene shell, 2 mm wall and 2 mm base, density about 900 kg/m³.
CUP_PHYSICS = dict(mass_kg=.050, com_m=[0., 0., .055], inertia_kg_m2=[.00009, .00009, .000073],
                   static_friction=1.05, dynamic_friction=.85, restitution=.02)


def moving_cup(path: Path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    from scipy.spatial import ConvexHull

    stage = Usd.Stage.Open(str((PROPS / "cup.usd").resolve()))
    root = stage.GetDefaultPrim()
    surface = root.GetChild("Surface")
    surface.RemoveAPI(UsdPhysics.MeshCollisionAPI)
    surface.RemoveAPI(UsdPhysics.CollisionAPI)
    UsdPhysics.RigidBodyAPI.Apply(root)
    props = UsdPhysics.MassAPI.Apply(root)
    props.CreateMassAttr(CUP_PHYSICS["mass_kg"])
    props.CreateCenterOfMassAttr(Gf.Vec3f(*CUP_PHYSICS["com_m"]))
    props.CreateDiagonalInertiaAttr(Gf.Vec3f(*CUP_PHYSICS["inertia_kg_m2"]))
    props.CreatePrincipalAxesAttr(Gf.Quatf(1))
    mat = UsdShade.Material.Define(stage, "/Cup/Contact")
    material = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    material.CreateStaticFrictionAttr(CUP_PHYSICS["static_friction"])
    material.CreateDynamicFrictionAttr(CUP_PHYSICS["dynamic_friction"])
    material.CreateRestitutionAttr(CUP_PHYSICS["restitution"])
    # Each part spans one angular sector. Splitting the base from the wall
    # prevents the convex hull from filling the cup or its central drain.
    sections = {
        "Wall": [(28, 1), (31, 1), (46, 110), (43.25, 110), (29, 5)],
        "Base": [(10, 1.5), (28, 0), (30, 0), (30, 3.6), (10, 3.6)],
    }
    count = 24
    for name, section in sections.items():
        for index in range(count):
            angles = (np.array([index, index + 1]) - .5) * (2 * np.pi / count)
            points = np.array([[r*np.cos(a), r*np.sin(a), z] for a in angles for r, z in section]) / 1000
            faces = ConvexHull(points).simplices
            mesh = UsdGeom.Mesh.Define(stage, f"/Cup/{name}_{index}")
            mesh.CreatePointsAttr(points.astype(np.float32))
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            mesh.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.MakeInvisible()
            prim = mesh.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
    path.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(path.resolve()))
    return str(path.resolve())
