"""Offline AprilTag grid calibration. Matrices are parent_from_child in metres."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

from .assets import joint_pose, vector
from .robot_files import default_urdf
from .policy import CAMERAS

MOUNTS = dict(zip(CAMERAS, ("mid_camera_link", "fl_camera_link", "fr_camera_link")))


def pose(rot, t):
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = np.asarray(t).ravel()
    return m


def transform(value):
    a = np.asarray(value, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1])
        or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(a[:3, :3]) < 0.9999
    ):
        raise ValueError("Expected rigid 4x4 transform")
    return a


def mount_pose(tree, name, q):
    if len(q) != 14 or not np.isfinite(q).all():
        raise ValueError("Require left-first 14 actual joint values")
    angles = {f"{side}_joint{i + 1}": q[j * 7 + i] for j, side in enumerate(["fl", "fr"]) for i in range(6)}
    joints = {j.find("child").get("link"): j for j in tree.findall("joint")}
    if name not in joints:
        raise ValueError("Missing camera mount " + name)
    out = np.eye(4)
    while name in joints:
        joint = joints[name]
        xyz, rot = joint_pose(joint)
        if joint.get("type") != "fixed":
            axis = vector(joint.find("axis").get("xyz"))
            rot *= R.from_rotvec(axis * angles[joint.get("name")])
        out = pose(rot.as_matrix(), xyz) @ out
        name = joint.find("parent").get("link")
    return out


def corners(board, ident):
    cols, rows, size, gap = [board[k] for k in ("cols", "rows", "size_m", "gap_m")]
    i = ident - board.get("first_id", 0)
    if not 0 <= i < rows * cols or min(size, cols, rows) <= 0 or gap < 0:
        raise ValueError("Unexpected tag ID or dimensions")
    x, y = (i % cols) * (size + gap), (i // cols) * (size + gap)
    return np.array([[x, y, 0], [x + size, y, 0], [x + size, y + size, 0], [x, y + size, 0]], float)


def detect(img, board, k):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
    corners2d, ids, _ = detector.detectMarkers(img)
    if ids is None or len(ids) < 2 or len(np.unique(ids)) != len(ids):
        raise ValueError("Need at least two distinct AprilTags in each image")
    obj = np.vstack([corners(board, int(i)) for i in ids.ravel()])
    px = np.concatenate(corners2d).reshape(-1, 2).astype(float)
    ok, r, t = cv2.solvePnP(obj, px, k, None)
    if not ok or t[2, 0] <= 0:
        raise ValueError("Grid pose not recovered")
    return pose(cv2.Rodrigues(r)[0], t), obj, px


def solve(train, base_board, fixed):
    if fixed:
        estimates = [np.linalg.inv(mount) @ base_board @ np.linalg.inv(obs) for mount, obs in train]
        if not estimates:
            raise ValueError("Missing high camera samples")
        return pose(
            R.from_matrix(np.array([x[:3, :3] for x in estimates])).mean().as_matrix(),
            np.median([x[:3, 3] for x in estimates], axis=0),
        )
    if len(train) < 5:
        raise ValueError("At least five training poses required, aim for 20–30")
    mounts, obs = map(np.asarray, zip(*train))
    span = R.from_matrix(mounts[:, :3, :3] @ mounts[0, :3, :3].T).as_rotvec()
    if np.linalg.svd(span, compute_uv=False)[1] < 0.2:
        raise ValueError("Need rotations around independent axes")
    rot, t = cv2.calibrateHandEye(
        list(mounts[:, :3, :3]),
        list(mounts[:, :3, 3]),
        list(obs[:, :3, :3]),
        list(obs[:, :3, 3]),
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    return transform(pose(rot, t))


def validate(mount, optical, board, obs, obj, px, k):
    expected = np.linalg.inv(mount @ optical) @ board
    pred = cv2.projectPoints(obj, cv2.Rodrigues(expected[:3, :3])[0], expected[:3, 3], k, None)[0].reshape(
        -1, 2
    )
    delta = mount @ optical @ obs
    return dict(
        pixel_errors=np.linalg.norm(pred - px, axis=1).tolist(),
        translation_mm=float(np.linalg.norm(delta[:3, 3] - board[:3, 3]) * 1000),
        rotation_deg=float(np.rad2deg(R.from_matrix(delta[:3, :3] @ board[:3, :3].T).magnitude())),
    )


def calibrate(manifest, urdf, output):
    config = json.loads(manifest.read_text())
    tree = ET.parse(urdf).getroot()
    board = transform(config["base_from_board"])
    grid = config["board"]
    optical = {}
    report = {
        "table_plane_base": dict(
            normal=board[:3, 2].tolist(),
            point_m=(board[:3, 3] + board[:3, 2] * grid.get("thickness_m", 0.0)).tolist(),
        ),
        "cameras": {},
    }
    if config.get("synthetic"):
        report["synthetic"] = True
    if "board_from_table" in config:
        report["base_from_table"] = (board @ transform(config["board_from_table"])).tolist()
    for name in CAMERAS:
        cam = config["cameras"][name]
        k = np.asarray(cam["K"], float).reshape(3, 3)
        if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("Invalid camera matrix")
        distortion = np.array(cam.get("D", [0.0] * 5), float)
        mount = cam.get("mount", MOUNTS[name])
        train, heldout = [], []
        seen = set()
        for row in cam["frames"]:
            filename = (manifest.parent / row["image"]).resolve()
            if filename in seen:
                raise ValueError("Repeated image: " + str(filename))
            seen.add(filename)
            img = cv2.imread(str(filename), cv2.IMREAD_GRAYSCALE)
            if img is None or list(img.shape[::-1]) != cam["resolution"]:
                raise ValueError(f"Check image dimensions: {filename}")
            if np.any(distortion):
                img = cv2.undistort(img, k, distortion)
            obs, obj, px = detect(img, grid, k)
            m = (
                transform(row["base_from_mount"])
                if "base_from_mount" in row
                else mount_pose(tree, mount, row["qpos"])
            )
            if row.get("holdout"):
                heldout.append((m, transform(row.get("base_from_board", board)), obs, obj, px))
            else:
                if "base_from_board" in row and not np.allclose(transform(row["base_from_board"]), board):
                    raise ValueError("Keep the board stationary during training")
                train.append((m, obs))
        if not heldout:
            raise ValueError("Mark independent validation images with holdout=true")
        result = solve(train, board, name == "cam_high")
        optical[name] = dict(
            mount=mount,
            K=k.tolist(),
            resolution=cam["resolution"],
            D=[0.0] * 5,
            parent_from_optical=result.tolist(),
        )
        metrics = [validate(m, result, reference, obs, obj, px, k) for m, reference, obs, obj, px in heldout]
        errors = np.concatenate([row.pop("pixel_errors") for row in metrics])
        report["cameras"][name] = dict(
            train=len(train),
            holdout=metrics,
            mean_px=float(errors.mean()),
            max_px=float(errors.max()),
            rms_px=float(np.sqrt((errors**2).mean())),
            max_translation_mm=max(row["translation_mm"] for row in metrics),
            max_rotation_deg=max(row["rotation_deg"] for row in metrics),
        )
    output.mkdir(parents=True, exist_ok=True)
    for key, data in (("optical", optical), ("validation", report)):
        (output / (key + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return report


def extract(hdf, config, output, every, resize_intrinsics=False):
    """Sample an already synchronized, stationary real recording. No robot commands."""
    data = json.loads(config.read_text())
    if every < 1:
        raise ValueError("Sampling interval must be positive")
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(hdf) as f:
        if f.attrs.get("sim", False):
            raise ValueError("Expected real recording")
        stamps = f["rollout/sample_timestamp"][:]
        if stamps.ndim != 1 or not len(stamps) or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
            raise ValueError("Require finite, increasing sample timestamps")
        if f["observations/qpos"].shape != (len(stamps), 14):
            raise ValueError("Expected 14 joint readings per frame")
        for name in CAMERAS:
            cam = data["cameras"][name]
            images = f["observations/images/" + name]
            if images.ndim != 4 or images.shape[0] != len(stamps) or images.shape[-1] != 3 or images.dtype != np.uint8:
                raise ValueError(f"{name}: expected synchronized RGB images")
            h, w = images.shape[1:3]
            sw, sh = cam["resolution"]
            if [w, h] != [sw, sh]:
                if not resize_intrinsics or min(sw, sh) <= 0 or w * sh != h * sw:
                    raise ValueError(f"{name}: {w}x{h} images vs {sw}x{sh} intrinsics. "
                                     "Use matching K or --resize-intrinsics for an uncropped uniform resize.")
                k = np.asarray(cam["K"], float).reshape(3, 3)
                k[:2] *= w / sw
                cam.update(K=k.ravel().tolist(), resolution=[w, h], resized_from=[sw, sh])
        for name in CAMERAS:
            cam = data["cameras"][name]
            cam["frames"] = []
            key = dict(zip(CAMERAS, ("high", "left", "right")))[name]
            for i in range(0, len(stamps), every):
                if any(
                    f"rollout/valid_mask/{field}" in f and not f[f"rollout/valid_mask/{field}"][i]
                    for field in ("qpos", "camera_" + key)
                ):
                    continue
                qpos = f["observations/qpos"][i]
                if not np.isfinite(qpos).all():
                    raise ValueError(f"Invalid joint readings at frame {i}")
                topic_times = {}
                for topic in ("camera_" + key, "front_left", "front_right"):
                    stream = f.get("rollout/topic_timestamp/" + topic)
                    if stream is not None:
                        stamp = float(stream[i])
                        if not np.isfinite(stamp):
                            raise ValueError(f"Invalid {topic} timestamp at frame {i}")
                        topic_times[topic] = stamp
                filename = f"{name}-{i:06}.png"
                if not cv2.imwrite(str(output / filename), f["observations/images/" + name][i][:, :, ::-1]):
                    raise OSError(filename)
                cam["frames"].append(
                    dict(
                        image=filename,
                        qpos=qpos.tolist(),
                        topic_timestamp=topic_times,
                        timestamp=float(stamps[i]),
                        holdout=len(cam["frames"]) % 5 == 4,
                    )
                )
    (output / "samples.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--urdf", type=Path, default=default_urdf())
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--every", type=int, default=30)
    parser.add_argument("--resize-intrinsics", action="store_true",
                        help="Scale K only when the recording is an uncropped uniform resize")
    args = parser.parse_args()
    if args.extract:
        extract(args.extract, args.manifest, args.output, args.every, args.resize_intrinsics)
    else:
        print(json.dumps(calibrate(args.manifest, args.urdf, args.output), indent=2))
