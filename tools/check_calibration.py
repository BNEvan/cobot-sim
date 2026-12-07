"""Exercise AprilTag detection, pose solving and USD authoring with synthetic data."""

import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from cobot_sim.calibration import calibrate, corners, pose
from cobot_sim.cameras import author_cameras
from cobot_sim.robot_files import default_urdf, default_usd


def raster(grid):
    scale = 4000
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    count = grid["rows"] * grid["cols"]
    first = grid["first_id"]
    extent = corners(grid, first + count - 1)[2]
    image = np.full(tuple(np.rint(extent[1::-1] * scale).astype(int)), 255, np.uint8)
    side = round(grid["size_m"] * scale)
    for ident in range(first, first + count):
        x, y = np.rint(corners(grid, ident)[0, :2] * scale).astype(int)
        image[y:y + side, x:x + side] = cv2.aruco.generateImageMarker(dictionary, ident, side)
    return image, extent / 2, scale


def render(board, scale, k, obs):
    # Map texel centres to physical coordinates, supersample, then integrate into pixels.
    plane = np.array([[1 / scale, 0, .5 / scale], [0, 1 / scale, .5 / scale], [0, 0, 1]])
    zoom = np.array([[3, 0, 1], [0, 3, 1], [0, 0, 1]])
    homography = zoom @ k @ obs[:3, [0, 1, 3]] @ plane
    high = cv2.warpPerspective(board, homography, (1920, 1440), borderValue=255)
    return cv2.resize(high, (640, 480), interpolation=cv2.INTER_AREA)


def optical(stage, path):
    usd = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetLocalTransformation()
    return np.asarray(usd).T @ np.diag([1, -1, -1, 1])


def main():
    root = Path("build/diagnostics")
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="synthetic-grid-", dir=root))
    print(out, flush=True)
    config = json.loads(Path("tools/grid.example.json").read_text())
    config["synthetic"] = True
    image, center, scale = raster(config["board"])
    reference = pose(np.diag([1., -1., -1.]), [.48, .05, .803])
    config["base_from_board"] = reference.tolist()
    stage = Usd.Stage.Open(str(default_usd()))
    stage.SetEditTarget(stage.GetSessionLayer())
    paths = author_cameras(stage)
    truth = {key: optical(stage, path) for key, path in paths.items()}
    rng = np.random.default_rng(501)
    for name, cam in config["cameras"].items():
        k = np.asarray(cam["K"]).reshape(3, 3)
        k[:2] *= 640 / cam["resolution"][0]
        cam.update(K=k.tolist(), resolution=[640, 480], frames=[])
        fixed = name == "cam_high"
        for i in range(10 if fixed else 25):
            holdout = i % 5 == 4
            angles = rng.uniform(-.45, .45, 3)
            target = rng.uniform([-.02, -.02, .40], [.02, .02, .52])
            if fixed and not holdout:
                angles, target = [.24, -.2, .15], [0, 0, .45]
            rot = Rotation.from_euler("xyz", angles).as_matrix()
            obs = pose(rot, target - rot @ center)
            if not fixed or i == 0:
                mount = reference @ np.linalg.inv(obs) @ np.linalg.inv(truth[name])
            row = dict(image=f"{name}-{i:02}.png", holdout=holdout, base_from_mount=mount.tolist())
            if fixed and holdout:
                row["base_from_board"] = (mount @ truth[name] @ obs).tolist()
            px = render(image, scale, k, obs)
            if not cv2.imwrite(str(out / row["image"]), px):
                raise OSError(row["image"])
            cam["frames"].append(row)
    manifest = out / "samples.json"
    manifest.write_text(json.dumps(config, indent=2))
    report = calibrate(manifest, default_urdf(), out)
    solved = json.loads((out / "optical.json").read_text())
    paths = author_cameras(stage, optical=out / "optical.json")
    for name, path in paths.items():
        actual = optical(stage, path)
        np.testing.assert_allclose(actual, solved[name]["parent_from_optical"], atol=1e-9)
        row = report["cameras"][name]
        print(name, "RMS px %.3f, max mm %.3f, max deg %.3f" %
              (row["rms_px"], row["max_translation_mm"], row["max_rotation_deg"]))
        assert row["rms_px"] < 2 and row["max_translation_mm"] < 5 and row["max_rotation_deg"] < 1
        assert np.linalg.norm(actual[:3, 3] - truth[name][:3, 3]) < .005
        assert Rotation.from_matrix(actual[:3, :3] @ truth[name][:3, :3].T).magnitude() < np.deg2rad(1)
    print("PASS synthetic calibration and USD optical transforms")


if __name__ == "__main__":
    main()
