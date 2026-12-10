"""Author Cobot optical sensors and fixed workcell review cameras."""
import json
from pathlib import Path

import numpy as np

from .policy import CAMERAS

TOP_DOWN_CAMERA = "cam_topdown"
HIGH_TILT_XYZ_DEG = (-30., 0., 0.)
REVIEW_POSES = {
    "cam_overview": ((2.18, -1.52, 1.85), (.40, 0., .80), 58.),
    "cam_front_left": ((1.45, 1.08, 1.58), (.58, .04, .83), 56.),
    "cam_front_right": ((1.45, -1.08, 1.58), (.58, -.04, .83), 56.),
    "cam_side": ((.78, .92, 1.04), (.49, .30, .80), 53.),
}
REVIEW_CAMERAS = (TOP_DOWN_CAMERA, *REVIEW_POSES)


def default_optical_pose(name):
    """Approximate camera_link_from_optical for the stock DaBai mounts, in metres."""
    from scipy.spatial.transform import Rotation

    # The housing front is ~21 mm along mount Z. The mount origin is
    # 12 mm off the gripper centreline. Keep image right/down along -X/-Y.
    pose = np.diag([-1., -1., 1., 1.])
    pose[:3, 3] = (-.012, 0., .022)
    if name == "cam_high":
        # Keep the downward view without adding sideways tilt at the mount.
        tilt = Rotation.from_euler("xyz", HIGH_TILT_XYZ_DEG, degrees=True)
        pose[:3, :3] = tilt.as_matrix() @ pose[:3, :3]
    return pose


def author_cameras(stage, width=640, height=480):
    from pxr import Gf, UsdGeom

    mounts = {"cam_high": "mid_camera_link", "cam_left_wrist": "fl_camera_link",
              "cam_right_wrist": "fr_camera_link"}
    from .assets import migration_file
    archive = Path("real2sim_trans/task2-sources.tar.gz")
    real = json.loads(migration_file(archive, "docs/live-camera-info.json"))["cameras"] if archive.is_file() else None
    defaults = dict(zip(CAMERAS, ("f", "l", "r"), strict=True))
    paths = {}
    for name, mount in mounts.items():
        entry = {}
        if real is not None:
            recorded = real[defaults[name]]
            entry = {"K": recorded["K"], "resolution": [recorded["width"], recorded["height"]], "D": recorded["D"]}
        candidates = [p for p in stage.Traverse() if p.GetName() == mount]
        if len(candidates) != 1:
            raise ValueError(f"Expected one USD mount named {mount} for {name}, found {len(candidates)}")
        path = candidates[0].GetPath().AppendChild(name)
        cam = UsdGeom.Camera.Define(stage, path)
        cam.ClearXformOpOrder()
        # Optical axes are right/down/forward; USD's camera axes are right/up/back.
        transform = default_optical_pose(name) @ np.diag([1., -1., -1., 1.])
        cam.MakeMatrixXform().Set(Gf.Matrix4d(*transform.T.reshape(-1)))
        # Aperture uses a fitted square-pixel pinhole. Shift the optical center using the USD aperture offset.
        K = np.array(entry.get("K", [1243, 0, 816, 0, 1243, 612, 0, 0, 1])).reshape(3, 3)
        source_width, source_height = entry.get("resolution", [1632, 1224])
        fx, fy = K[0, 0] * width / source_width, K[1, 1] * height / source_height
        cx, cy = K[0, 2] * width / source_width, K[1, 2] * height / source_height
        cam.CreateFocalLengthAttr(20.)
        cam.CreateHorizontalApertureAttr(20 * width / fx)
        cam.CreateVerticalApertureAttr(20 * height / fy)
        cam.CreateHorizontalApertureOffsetAttr(20 * (width / 2 - cx) / fx)
        cam.CreateVerticalApertureOffsetAttr(20 * (cy - height / 2) / fy)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.015, 35.))
        if any(entry.get("D", ())):
            raise ValueError(f"{name}: supply rectified pinhole calibration for this rollout implementation")
        paths[name] = str(path)
    return paths


def author_review_cameras(stage, width, height, *, overhead_only=False):
    from pxr import Gf, UsdGeom
    from .workbench import TABLE_CENTER_M, TABLE_SIZE_M

    aspect = width / height
    root = "/World/ReviewCameras"
    UsdGeom.Scope.Define(stage, root)

    def define(name, eye, target, up, aperture):
        path = f"{root}/{name}"
        camera = UsdGeom.Camera.Define(stage, path)
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse())
        camera.CreateFocalLengthAttr(24.)
        camera.CreateHorizontalApertureAttr(aperture)
        camera.CreateVerticalApertureAttr(aperture / aspect)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.015, 10.))
        return path

    centre = Gf.Vec3d(*TABLE_CENTER_M)
    height_above_table = 2.
    span = 1.25 * max(TABLE_SIZE_M[1], TABLE_SIZE_M[0] * aspect)
    # +X points up in the image, placing the robot's +Y arm on the left.
    paths = {TOP_DOWN_CAMERA: define(TOP_DOWN_CAMERA, centre + Gf.Vec3d(0, 0, height_above_table),
                                     centre, Gf.Vec3d(1, 0, 0), 24. * span / height_above_table)}
    if not overhead_only:
        for name, (eye, target, horizontal_fov) in REVIEW_POSES.items():
            aperture = 48. * np.tan(np.deg2rad(horizontal_fov / 2))
            paths[name] = define(name, Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1), aperture)
    return paths
