"""Generate the fixed-base Cobot URDF from the pinned manufacturer model."""
import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

PIN = "f799ae0192c0c2bbd502ec4d9bbec8c2633acd1a"
SOURCE = "aloha_new_description/urdf/aloha_tracer2_dabai_dark.urdf"
CALIBRATION = "scene/teleop/calibration_outputs/arm_extrinsics_final_unified_zminus025_20260629_131357.json"
MID_POSE = "scene/teleop/fix_mid_camera_pose.py"
REAR_POSE = "task2-supplement/poses/home_poses.data-disk.yaml"
ACTIVE = {f"{side}_joint{i}" for side in ("fl", "fr") for i in range(1, 9)}
STOCK_TOWER_NODES = {"body_019", "body_033", "body_035", "body_037", "body_043",
                     "body_053", "body_055", "body_056"}


def migration_file(archive, name):
    with tarfile.open(archive) as tf:
        for candidate in (name, "./" + name):
            try:
                member = tf.getmember(candidate)
            except KeyError:
                continue
            if member.isfile():
                return tf.extractfile(member).read()
    raise ValueError(f"{archive} is missing {name}")


def vector(value):
    return np.fromstring(value, sep=" ")


def origin(xyz, rotation):
    return ET.Element("origin", xyz=" ".join(f"{v:.10g}" for v in xyz),
                      rpy=" ".join(f"{v:.10g}" for v in rotation.as_euler("xyz")))


def joint_pose(joint):
    pose = joint.find("origin")
    if pose is None:
        return np.zeros(3), Rotation.identity()
    return vector(pose.get("xyz", "0 0 0")), Rotation.from_euler("xyz", vector(pose.get("rpy", "0 0 0")))


def seat_wrist_camera(link):
    # In camera_link, the pinned CAD rear face is at Z = -0.744 mm and
    # the bracket face at -4.082 mm. Align their normals as well as the gap.
    # Only move the visual, keeping the calibrated optical frame unchanged.
    visual = link.find("visual")
    xyz, rotation = joint_pose(visual)
    correction = Rotation.from_euler("x", -.0017301)
    visual.remove(visual.find("origin"))
    visual.insert(0, origin(xyz + [0., 0., -.00333854], correction * rotation))


def freeze(joint, value=0):
    xyz, rotation = joint_pose(joint)
    kind = joint.get("type")
    if kind in {"revolute", "continuous", "prismatic"}:
        axis = joint.find("axis")
        direction = vector(axis.get("xyz")) if axis is not None else np.array([1., 0., 0.])
        direction /= np.linalg.norm(direction)
        if kind == "prismatic":
            xyz = xyz + rotation.apply(value * direction)
        else:
            rotation = rotation * Rotation.from_rotvec(value * direction)
    for child in list(joint):
        if child.tag not in {"parent", "child"}:
            joint.remove(child)
    joint.insert(0, origin(xyz, rotation))
    joint.set("type", "fixed")


def intermediate_frame(left, right):
    lateral = left - right
    lateral[2] = 0
    lateral /= np.linalg.norm(lateral)
    up = np.array([0., 0., 1.])
    return Rotation.from_matrix(np.column_stack((np.cross(lateral, up), lateral, up)))


def aligned_middle(transforms, left, right):
    touch_left, touch_right, touch_mid = (np.array(transforms[k]["matrix"]) for k in ("left", "right", "mid"))
    measured_left, measured_right = (m[:3, 3] for m in (touch_left, touch_right))
    alignment = intermediate_frame(left, right) * intermediate_frame(measured_left, measured_right).inv()
    delta = touch_mid[:3, 3] - (measured_left + measured_right) / 2
    return (left + right) / 2 + alignment.apply(delta), alignment * Rotation.from_matrix(touch_mid[:3, :3]), delta


def fixed_joint(name, parent, child, xyz, rotation):
    joint = ET.Element("joint", name=name, type="fixed")
    joint.append(origin(xyz, rotation))
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    return joint


def box_link(name, size):
    link = ET.Element("link", name=name)
    for kind in ("visual", "collision"):
        ET.SubElement(ET.SubElement(ET.SubElement(link, kind), "geometry"), "box", size=size)
    return link


def remove_branch(robot, link_name):
    for joint in list(robot.findall("joint")):
        if joint.find("parent").get("link") == link_name:
            remove_branch(robot, joint.find("child").get("link"))
        elif joint.find("child").get("link") == link_name and joint in list(robot):
            robot.remove(joint)
    for link in list(robot.findall("link")):
        if link.get("name") == link_name:
            robot.remove(link)


def count(robot):
    return {"links": len(robot.findall("link")),
            "active_joints": sum(j.get("type") != "fixed" for j in robot.findall("joint")),
            "meshes": len(robot.findall(".//mesh"))}


def simplify_fixed_arm_colliders(robot):
    """Build conservative box proxies around the fixed arm links."""
    outgoing = {joint.find("parent").get("link"): joint for joint in robot.findall("joint")
                if joint.get("name").split("_")[-1] in {"joint1", "joint2", "joint3", "joint4", "joint5", "joint6"}}
    for link in robot.findall("link"):
        name = link.get("name")
        if not name.startswith(("bl_", "br_", "mid_")) or not link.findall("collision"):
            continue
        for collision in link.findall("collision"):
            link.remove(collision)
        direction = joint_pose(outgoing[name])[0] if name in outgoing else np.zeros(3)
        length = np.linalg.norm(direction)
        # Wrist and finger links have short or offset origins. Keep a compact proxy.
        rotation = Rotation.identity()
        if length > 0.05:
            rotation, _ = Rotation.align_vectors([direction / length], [[0., 0., 1.]])
        collision = ET.SubElement(link, "collision")
        collision.append(origin(direction / 2, rotation))
        size = f"0.10 0.10 {length + 0.08:.5f}"
        ET.SubElement(ET.SubElement(collision, "geometry"), "box", size=size)


def remove_stock_tower(source, destination):
    """Remove the pinned DAE's old centre tower and screen submeshes.

    The pedestal ends at the front-arm mounting level and stays in the asset.
    """
    tree = ET.parse(source)
    root = tree.getroot()
    ns = root.tag[1:].split("}")[0]
    nodes = [(parent, child) for parent in root.iter() for child in parent
             if child.tag == f"{{{ns}}}node" and child.get("id") in STOCK_TOWER_NODES]
    if {node.get("id") for _, node in nodes} != STOCK_TOWER_NODES:
        raise ValueError("The stock tower IDs do not match the pinned chassis DAE")
    removed_geometries = set()
    for parent, node in nodes:
        geometry = node.find(f"{{{ns}}}instance_geometry")
        if geometry is not None:
            removed_geometries.add(geometry.get("url").removeprefix("#"))
        parent.remove(node)
    remaining = {instance.get("url").removeprefix("#") for instance in root.iter(f"{{{ns}}}instance_geometry")}
    bank = root.find(f"{{{ns}}}library_geometries")
    for geometry in list(bank):
        if geometry.get("id") in removed_geometries - remaining:
            bank.remove(geometry)
    ET.register_namespace("", ns)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return destination


def resolve_meshes(robot, upstream, output_dir):
    import os
    for mesh in robot.findall(".//mesh"):
        original = mesh.get("filename")
        if original.startswith("package://"):
            path = upstream / original.removeprefix("package://")
        else:
            path = Path(original)
        if not path.is_file():
            raise FileNotFoundError(f"Unresolved mesh: {original} -> {path}")
        mesh.set("filename", os.path.relpath(path.resolve(), output_dir.resolve()))


def fixed_poses(migration, left, right):
    source = migration or Path("real2sim_trans")
    main = source / "task2-sources.tar.gz"
    supplement = source / "task2-supplement.tar.gz"
    if migration is None and not main.exists() and not supplement.exists():
        # Nominal, symmetric layout for simulation without station measurements.
        center = (left + right) / 2 + [-.05, 0., .32]
        rear = {side: [0., 0., 0., 0., .3, 0., 0.] for side in ("rear_left", "rear_right")}
        return center, Rotation.identity(), None, [0., .6, -1., 0., np.pi / 2, 0.], rear
    for archive in (main, supplement):
        if not archive.is_file():
            raise FileNotFoundError(f"Missing {archive}. Supply both pose archives or omit both for simulation.")
    touch = json.loads(migration_file(main, CALIBRATION))
    script = ast.parse(migration_file(main, MID_POSE))
    pose_value = next(node.value.args[0] for node in script.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "FIXED_MID_CAMERA_Q6" for t in node.targets))
    poses = yaml.safe_load(migration_file(supplement, REAR_POSE))
    return (*aligned_middle(touch["transforms"], left, right), ast.literal_eval(pose_value), poses["poses"]["origin"])


def build(args):
    upstream = args.upstream.resolve()
    robot = ET.parse(upstream / SOURCE).getroot()
    baseline = count(robot)
    if baseline != {"links": 52, "active_joints": 36, "meshes": 99}:
        raise ValueError(f"Unexpected manufacturer model counts: {baseline}")

    joints = {joint.get("name"): joint for joint in robot.findall("joint")}
    left = joint_pose(joints["fl_base_joint"])[0]
    right = joint_pose(joints["fr_base_joint"])[0]
    mid_xyz, mid_rotation, delta, mid_q6, rear = fixed_poses(args.migration, left, right)
    # The manufacturer's empty footprint had two physical children. Anchor one
    # physical tree and reparent the torso without changing its world pose.
    chassis_xyz, chassis_rotation = joint_pose(joints["base_joint"])
    body_xyz, body_rotation = joint_pose(joints["body_joint"])
    body_joint = joints["body_joint"]
    body_joint.remove(body_joint.find("origin"))
    body_joint.insert(0, origin(chassis_rotation.inv().apply(body_xyz - chassis_xyz),
                               chassis_rotation.inv() * body_rotation))
    body_joint.find("parent").set("link", "base_link")
    # Give the footprint a rigid body so PhysX anchors the actual ground frame.
    # Its tiny inertia is immaterial because the importer fixes it to the world.
    footprint = robot.find("./link[@name='footprint']")
    inertial = ET.SubElement(footprint, "inertial")
    ET.SubElement(inertial, "mass", value=".001")
    ET.SubElement(inertial, "inertia", ixx=".000001", ixy="0", ixz="0",
                  iyy=".000001", iyz="0", izz=".000001")
    remove_branch(robot, "camera_stand_1_Link")

    for element in list(robot):
        name = element.get("name", "")
        if name.startswith("fl_") and name != "fl_base_joint" and element.tag in {"link", "joint"}:
            clone = deepcopy(element)
            clone.set("name", name.replace("fl_", "mid_", 1))
            for child in clone.iter():
                if child.get("link", "").startswith("fl_"):
                    child.set("link", child.get("link").replace("fl_", "mid_", 1))
            robot.append(clone)

    spacer_height = 0.320
    spacer_center = mid_xyz - [0, 0, spacer_height / 2]
    robot.append(box_link("mid_riser", "0.08 0.08 0.32"))
    robot.append(fixed_joint("mid_riser_mount", "body_Link", "mid_riser", spacer_center, Rotation.identity()))
    robot.append(fixed_joint("mid_base_joint", "mid_riser", "mid_base_link", [0, 0, spacer_height / 2], mid_rotation))
    poses_by_prefix = {"bl": rear["rear_left"], "br": rear["rear_right"], "mid": mid_q6 + [0.]}
    for joint in robot.findall("joint"):
        name = joint.get("name")
        if name in ACTIVE or joint.get("type") == "fixed":
            continue
        prefix, _, suffix = name.partition("_joint")
        value = 0.
        if prefix in poses_by_prefix and suffix.isdecimal():
            index = int(suffix)
            pose = poses_by_prefix[prefix]
            value = pose[index - 1] if index <= 6 else np.clip(pose[6], 0., .08) * (.5 if index == 7 else -.5)
            if index >= 7:
                limits = joint.find("limit")
                if limits is not None and not float(limits.get("lower", 0)) <= value <= float(limits.get("upper", 0)):
                    value = -value
        freeze(joint, value)

    actual_active = {j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed"}
    if actual_active != ACTIVE:
        raise ValueError(f"Unexpected articulation topology: {sorted(actual_active)}")
    for name, size, height in (("base_link", "0.78 0.55 0.22", 0.11),
                               ("body_Link", "0.55 0.42 0.62", 0.46)):
        link = robot.find(f"./link[@name='{name}']")
        for collision in link.findall("collision"):
            link.remove(collision)
        collision = ET.SubElement(link, "collision")
        collision.append(origin([0, 0, height], Rotation.identity()))
        ET.SubElement(ET.SubElement(collision, "geometry"), "box", size=size)
    simplify_fixed_arm_colliders(robot)
    # The CAD wrist collision mesh contains long disconnected appendages.
    # Keep the wrist body compact; retain both actual finger collision meshes.
    for side in ("fl", "fr"):
        seat_wrist_camera(robot.find(f"./link[@name='{side}_camera_link']"))
        wrist = robot.find(f"./link[@name='{side}_link6']")
        for collision in wrist.findall("collision"):
            wrist.remove(collision)
        collision = ET.SubElement(wrist, "collision")
        collision.append(origin([0., 0., .023], Rotation.identity()))
        ET.SubElement(ET.SubElement(collision, "geometry"), "box", size=".13 .08 .087")

    # Check the complete tree before handing it to the importer.
    links = {link.get("name") for link in robot.findall("link")}
    parents = {}
    for joint in robot.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        if parent not in links or child not in links or child in parents:
            raise ValueError(f"Invalid link graph at {joint.get('name')}")
        parents[child] = parent
    if links - parents.keys() != {"footprint"}:
        raise ValueError("The robot must have a single footprint root")
    for child in links:
        visited = set()
        while child in parents:
            if child in visited:
                raise ValueError("The robot link graph contains a cycle")
            visited.add(child)
            child = parents[child]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"upstream_pin": PIN, "baseline": baseline, "result": count(robot),
              "active_joints": sorted(actual_active),
              "pose_source": "nominal" if delta is None else "migration",
              "mid_touch_delta_m": None if delta is None else delta.tolist(), "mid_origin_m": mid_xyz.tolist(),
              "riser_m": spacer_height, "fixed_mid_q6": mid_q6, "rear_pose": rear,
              "body_mesh_override": str(args.body_mesh) if args.body_mesh else None}
    if args.topology_only:
        args.output.with_suffix(".topology.json").write_text(json.dumps(report, indent=2) + "\n")
    else:
        body_mesh = args.body_mesh
        if body_mesh is None:
            body_mesh = remove_stock_tower(upstream / "aloha_new_description/meshes/body_v2.dae",
                                           args.output.parent / "derived/body_without_stock_tower.dae")
        robot.find("./link[@name='body_Link']/visual/geometry/mesh").set("filename", str(body_mesh.resolve()))
        report["body_visual"] = str(body_mesh.resolve())
        if args.body_mesh is None:
            report["removed_stock_tower_nodes"] = sorted(STOCK_TOWER_NODES)
        resolve_meshes(robot, upstream, args.output.parent)
        ET.indent(robot)
        ET.ElementTree(robot).write(args.output, encoding="utf-8", xml_declaration=True)
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--migration", type=Path, help="Require pose archives here (auto-detected in real2sim_trans by default)")
    parser.add_argument("--output", type=Path, default=Path("build/cobot.urdf"))
    parser.add_argument("--topology-only", action="store_true", help="Validate and report the link graph without resolving meshes")
    parser.add_argument("--body-mesh", type=Path, help="Derived visual mesh with removed screen geometry")
    build(parser.parse_args())
