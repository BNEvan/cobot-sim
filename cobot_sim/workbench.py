"""Build a scene layer referencing the aligned workbench and its materials."""
import argparse
import os
from pathlib import Path

TABLE_CENTER_M = (.8, 0., .7569)
TABLE_SIZE_M = (.781, .971)
WORKBENCH = Path("build/workbench.usda")
CUBE_LAYOUTS = {
    "original": ((.49, .20), (.49, .40)),
    "center-left": ((.63, .26), (.61, .15)),
}


def workbench_args():
    return ["--workbench", str(WORKBENCH)] if WORKBENCH.is_file() else []


def build(appearance, output):
    from pxr import Gf, Usd, UsdGeom

    original = Usd.Stage.Open(str(appearance.resolve()))
    if not original or not original.GetPrimAtPath("/World/Table"):
        raise ValueError("Expected the reconstruction's /World/Table prim")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output.resolve()))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Workbench")
    stage.SetDefaultPrim(root.GetPrim())
    reference = UsdGeom.Xform.Define(stage, "/Workbench/Reconstruction")
    reference.GetPrim().GetReferences().AddReference(os.path.relpath(appearance.resolve(), output.parent.resolve()),
                                                    "/World")
    reference.AddTranslateOp().Set(Gf.Vec3d(0, 0, .7574))
    for name in ("Floor", "Robot", "Sheet", "Cup", "Potato", "Lights", "PhysicsScene"):
        child = stage.GetPrimAtPath(f"/Workbench/Reconstruction/{name}")
        if child:
            child.SetActive(False)
    stage.GetRootLayer().Save()
    print(output.resolve())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--appearance", type=Path, default=Path("real2sim_trans/cobot-appearance-v2(1).usdz"))
    cli.add_argument("--output", type=Path, default=WORKBENCH)
    args = cli.parse_args()
    build(args.appearance, args.output)
