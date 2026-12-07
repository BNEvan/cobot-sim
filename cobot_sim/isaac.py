"""Isaac Sim 6.2 launch, robot import and Stage 0 render/policy probe."""
import ssl  # Load this environment's OpenSSL before Kit or Isaac Lab.
import argparse
import json
from pathlib import Path
import subprocess
import threading
import time


def report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2), flush=True)


class MemoryMonitor:
    def __init__(self):
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.gpu_mib = []
        self.ram_mib = []

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self.thread.join()

    def _sample(self):
        while not self._stop.is_set():
            total = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    total[key] = int(value.split()[0])
            self.ram_mib.append((total["MemTotal"] - total["MemAvailable"]) // 1024)
            try:
                gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=3, check=True)
                self.gpu_mib.append([int(row.split(",")[1]) for row in gpu.stdout.splitlines()])
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            self._stop.wait(.25)

    def summary(self):
        return {"gpu_peak_mib_by_index": list(map(max, zip(*self.gpu_mib))) if self.gpu_mib else None,
                "system_ram_peak_used_mib": max(self.ram_mib, default=None),
                "gpu_samples": len(self.gpu_mib)}


def import_robot(args):
    from pxr import Sdf, Usd, UsdPhysics, UsdUtils
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    from .assets import ACTIVE
    from .cameras import author_cameras

    args.output.mkdir(parents=True, exist_ok=True)
    settings = URDFImporterConfig(urdf_path=str(args.urdf.resolve()), usd_path=str(args.output.resolve()),
                                  fix_base=True, merge_fixed_joints=False, collision_from_visuals=False,
                                  merge_mesh=False, allow_self_collision=True, joint_target_type="position",
                                  override_joint_stiffness={name: 2500. if name[-1] in "78" else 140.
                                                            for name in ACTIVE},
                                  override_joint_damping={name: 65. if name[-1] in "78" else 24.
                                                          for name in ACTIVE})
    importer = URDFImporter()
    importer.config = settings
    filename = importer.import_urdf()
    stage = Usd.Stage.Open(filename)
    if not stage or not stage.GetDefaultPrim():
        raise RuntimeError(f"Importer failed to produce a default robot prim in {filename}")
    physics = stage.GetDefaultPrim().GetVariantSet("Physics")
    if "physx" in physics.GetVariantNames():
        physics.SetVariantSelection("physx")
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    joints = {p.GetName() for p in stage.Traverse()
              if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)}
    if len(roots) != 1 or joints != ACTIVE:
        raise RuntimeError(f"Invalid robot asset: roots={roots}, joints={sorted(joints)}")
    # Keep inter-arm and workcell contacts. Filter same-arm CAD overlaps
    # that are already excluded by the real joint geometry.
    for side in ("fl_", "fr_", "bl_", "br_", "mid_"):
        arm = [p for p in stage.Traverse()
               if p.GetName().startswith(side) and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        for prim in arm:
            others = [other.GetPath() for other in arm if other != prim]
            if others:
                UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(others)
    root_joint = next(p for p in stage.Traverse()
                      if p.GetName() == "root_joint" and p.IsA(UsdPhysics.FixedJoint))
    UsdPhysics.FixedJoint(root_joint).GetBody0Rel().SetTargets([])
    # A root API on the base body describes a floating PhysX articulation.
    # Move the importer declarations to the joint that attaches it to world.
    if roots[0] != root_joint:
        original = roots[0]
        root_apis = {"PhysicsArticulationRootAPI", "NewtonArticulationRootAPI", "PhysxArticulationAPI"}
        schemas = original.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
        original.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit([s for s in schemas if s not in root_apis]))
        for schema in schemas:
            if schema in root_apis:
                root_joint.AddAppliedSchema(schema)
        for attr in original.GetAuthoredAttributes():
            if attr.GetName().startswith("physxArticulation:") and attr.HasAuthoredValueOpinion():
                root_joint.CreateAttribute(attr.GetName(), attr.GetTypeName(), custom=False).Set(attr.Get())
    if [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)] != [root_joint]:
        raise RuntimeError("Expected exactly one articulation anchored by the world fixed joint")
    cameras = author_cameras(stage, optical=args.optical)
    output = args.output.resolve() / "cobot.usd"
    temporary = output.with_name(".cobot.candidate.usd")
    if not stage.Flatten(addSourceFileComment=False).Export(str(temporary)):
        raise RuntimeError(f"Failed to write {temporary}")
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(temporary))
    if unresolved:
        raise RuntimeError(f"Flattened USD has unresolved external dependencies: {unresolved}")
    temporary.replace(output)
    report(args.report, {"status": "passed", "usd": str(output), "articulation_root": str(root_joint.GetPath()),
                         "joint_names": sorted(joints), "cameras": cameras,
                         "camera_profile": "supplied" if args.optical else "approximate"})


def stage_geometry(args):
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    light = UsdLux.DistantLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(2500)
    light.AddRotateXYZOp().Set(Gf.Vec3f(30, -20, 0))
    floor = UsdGeom.Cube.Define(stage, "/World/Ground")
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -.05))
    floor.AddScaleOp().Set(Gf.Vec3f(2, 2, .05))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    for name, xyz in zip(("cam_high", "cam_left_wrist", "cam_right_wrist"),
                         ((.95, .2, .95), (.75, -.45, .58), (.75, .45, .58)), strict=True):
        cam = UsdGeom.Camera.Define(stage, f"/World/{name}")
        tf = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*xyz), Gf.Vec3d(0, 0, .13), Gf.Vec3d(0, 0, 1)).GetInverse()
        cam.MakeMatrixXform().Set(tf)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * args.height / args.width)
        cam.CreateFocalLengthAttr(20.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.02, 50))


def read_rgb(sensors, width, height):
    import numpy as np

    frames = {}
    for key, sensor in sensors.items():
        data, _ = sensor.get_data("rgb")
        if data is None:
            return None
        image = data.numpy()
        if image.shape[:2] != (height, width) or image.ndim != 3 or image.shape[2] < 3:
            raise RuntimeError(f"{key}: unexpected RGB shape {image.shape}")
        if image.dtype != np.uint8:
            raise RuntimeError(f"{key}: unexpected RGB dtype {image.dtype}")
        frames[key] = image[:, :, :3].copy()
    return frames


def run_probe(args, app):
    import numpy as np
    from isaaclab.sim import (SimulationCfg, SimulationContext, CuboidCfg, RigidBodyPropertiesCfg,
                              CollisionPropertiesCfg, MassPropertiesCfg, PreviewSurfaceCfg)
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaacsim.sensors.experimental.rtx import CameraSensor
    from isaaclab_visualizers.kit import KitVisualizerCfg
    from .policy import CAMERAS, CUBE_PROMPT, Policy, observation

    if min(args.width, args.height, args.requests) <= 0 or args.width * 3 != args.height * 4:
        raise ValueError("Use a positive 4:3 probe resolution so the camera framing stays constant")
    sim = SimulationContext(SimulationCfg(dt=1 / 120, device=args.device,
                                       visualizer_cfgs=[KitVisualizerCfg(headless=True)]))
    stage_geometry(args)
    cube = RigidObject(RigidObjectCfg(
        prim_path="/World/Cube", init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., .35)),
        spawn=CuboidCfg(size=(.12, .12, .12), rigid_props=RigidBodyPropertiesCfg(),
                        collision_props=CollisionPropertiesCfg(), mass_props=MassPropertiesCfg(mass=.15),
                        visual_material=PreviewSurfaceCfg(diffuse_color=(.15, .45, .82))),
    ))
    sensors = {name: CameraSensor(f"/World/{name}", resolution=(args.height, args.width), annotators=["rgb"])
               for name in CAMERAS}
    sim.reset()
    frames = None
    for _ in range(120):
        sim.step(render=False)
        app.update()
        frames = read_rgb(sensors, args.width, args.height)
        if frames and all(image.std() > 1 for image in frames.values()):
            break
    else:
        readiness = {}
        for name, sensor in sensors.items():
            data, _ = sensor.get_data("rgb")
            readiness[name] = None if data is None else float(data.numpy().std())
        raise RuntimeError(f"RGB warmup failed (per-camera pixel standard deviation): {readiness}")

    for _ in range(90):
        sim.step(render=False)
    cube.update(90 / 120)
    z = float(cube.data.root_pos_w.torch[0, 2])
    if not 0 < z < .20:
        raise RuntimeError(f"The physics probe cube did not fall onto the ground: z={z}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    for key, value in frames.items():
        from PIL import Image
        Image.fromarray(value).save(args.report.parent / f"{key}.png")
    details = {"device": args.device, "endpoint": args.endpoint, "rgb_shape": [args.height, args.width, 3],
               "cube_z_m": z, "requests": [], "policy_state_source": "synthetic_probe"}
    if args.endpoint:
        from contextlib import closing
        with closing(Policy(args.endpoint, args.timeout)) as client:
            for _ in range(args.requests):
                sim.step(render=False)
                app.update()
                frames = read_rgb(sensors, args.width, args.height)
                if frames is None:
                    raise RuntimeError("Camera returned an empty frame during the policy probe")
                state = np.zeros(14, dtype=np.float32)
                _, timing = client.infer(observation(state, frames, CUBE_PROMPT))
                details["requests"].append(timing)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    asset = sub.add_parser("import")
    asset.add_argument("--urdf", type=Path, default=Path("build/cobot.urdf"))
    asset.add_argument("--output", type=Path, default=Path("build/usd"))
    asset.add_argument("--report", type=Path, default=Path("runs/asset/import.json"))
    asset.add_argument("--optical", type=Path)
    probe = sub.add_parser("probe")
    probe.add_argument("--device", default="cuda:0")
    probe.add_argument("--width", type=int, default=640)
    probe.add_argument("--height", type=int, default=480)
    probe.add_argument("--endpoint")
    probe.add_argument("--requests", type=int, default=100)
    probe.add_argument("--timeout", type=float, default=120)
    probe.add_argument("--report", type=Path, default=Path("runs/stage0/probe.json"))
    args = parser.parse_args()

    scan = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
    if scan.returncode:
        report(args.report, {"status": "blocked", "error": (scan.stderr or scan.stdout).strip()})
        return 2
    from isaacsim import SimulationApp
    app = None
    try:
        with MemoryMonitor() as monitor:
            app = SimulationApp({"headless": True, "sync_loads": True})
            from isaacsim.core.utils.extensions import enable_extension
            enable_extension("isaacsim.asset.importer.urdf" if args.mode == "import"
                             else "isaacsim.sensors.experimental.rtx")
            if args.mode == "import":
                import_robot(args)
            else:
                details = run_probe(args, app)
        if args.mode == "probe":
            report(args.report, {"status": "passed", **details, "memory": monitor.summary()})
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report(args.report, {"status": "failed", "error": str(exc)})
        if app is not None:
            app.close(exit_code=1)
        return 1
    if app is not None:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
