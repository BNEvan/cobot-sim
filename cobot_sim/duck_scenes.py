"""Deterministic stratified sampling and geometric checks for duck demonstrations."""
import numpy as np
from scipy.spatial.transform import Rotation

from .workbench import TABLE_CENTER_M, TABLE_SIZE_M

# Each block starts with one demonstration from each arm, including both cup lifts.
SLOTS = [(kind, arm) for i in range(8)
         for kind, quota in (("near", 8), ("far", 7), ("cross", 5), ("diagonal", 3), ("middle", 2))
         if i < quota for arm in (0, 1)]


def horizontal_scene(scene):
    """Label the sampled duck orientation without steering the gripper."""
    yaw = scene["yaw"]
    side = abs(np.sin(yaw)) > abs(np.cos(yaw))
    plan = dict(scene, grasp="body" if side else "head_tail", grasp_reference="table_edge")
    plan.pop("wrist_yaw", None)  # Old demonstrations prescribed a wrist angle.
    return plan


def grasp_plan(index, seed, previous):
    """Balance grasp directions within each scene and arm, including on resume."""
    slot = index % len(SLOTS)
    kind, arm = SLOTS[slot]
    block = previous[index-slot:]
    group = [s for s in block if (s["kind"], s["arm"]) == (kind, arm)]
    total = SLOTS.count((kind, arm))
    extra_side = arm == (0 if kind == "cross" else 1)
    target = total // 2 + int(total % 2 and extra_side)
    remaining = target - sum(s.get("grasp") == "body" for s in group)
    # Retry the same grasp type on failure, even when one type is easier.
    rng = np.random.default_rng([block[0]["seed"] if block else seed, slot])
    lateral = rng.random() < remaining / (total - len(group))
    # Vary the heading around all four cardinal directions. The original
    # jitter remains ±30 degrees. Prefer headings underrepresented so far.
    counts = np.bincount([round(s["yaw"] / (np.pi/2)) % 4 for s in previous], minlength=4)
    rng = np.random.default_rng([seed, 9751])
    # The duck faces -Y at zero yaw. Sample the object, never the wrist.
    choices = np.array([1, 3] if lateral else [0, 2])
    quadrant = rng.choice(choices[counts[choices] == counts[choices].min()])
    yaw = (quadrant * np.pi/2 + rng.uniform(-np.pi/6, np.pi/6) + np.pi) % (2*np.pi) - np.pi
    return horizontal_scene(dict(yaw=float(yaw)))


def sample(index, seed, previous):
    kind, arm = SLOTS[index % len(SLOTS)]
    sign = 1 if arm == 0 else -1
    rng = np.random.default_rng(seed)
    u = rng.uniform
    best = -1
    selected = None
    for _ in range(64 if index < len(SLOTS) else 192):
        dx, cx = u(.50, .675), u(.51, .64)
        if kind == "near":
            dy, cy = u(.095, .34), u(.085, .315)
        elif kind == "cross":
            dy, cy = u(.17, .345), u(-.035, .045)
        elif kind == "middle":
            dy, cy = u(.015, .093), u(-.065, .115)
        elif kind == "far":
            dy, cy = u(.275, .345), -u(.255, .315)
        else:
            dy, cy = u(.17, .32), -u(.17, .305)
            if abs(dx - cx) < .095:
                continue
        duck, cup = [dx, sign*dy], [cx, sign*cy]
        xy = np.array([duck, cup])
        if np.linalg.norm(xy[0] - xy[1]) < .143:
            continue
        margin = np.array(TABLE_SIZE_M)/2 - abs(xy - TABLE_CENTER_M[:2])
        if (margin < np.array([[.05+.032], [.05+.046]])).any():
            continue
        score = min((np.linalg.norm(xy - [s["duck"], s["cup"]]) for s in previous), default=1.)
        if score > best:
            selected = duck, cup
            best = score
    if best < .035:
        return None
    duck, cup = selected
    return dict(seed=seed, arm=arm, kind=kind, paired=kind in ("far", "diagonal"),
                duck=duck, cup=cup, dest=[u(.515,.578), u(-.02,.02)],
                depth=.085, **grasp_plan(index, seed, previous))


def inside(duck, cup, hull):
    """Check all rotated duck vertices in the moving cup's reference frame."""
    local = Rotation.from_quat(duck[3:]).apply(hull) + duck[:3] - cup[:3]
    vertices = Rotation.from_quat(cup[3:]).inv().apply(local)
    heights = vertices[:, 2]
    radii = np.linalg.norm(vertices[:, :2], axis=1)
    # Model the tapered inner wall with 2 mm allowance for PhysX contacts.
    bore = np.interp(heights, [.0036, .005, .012, .109], [.0274, .029, .031, .04325])
    # The annular base leaves a 10 mm radius drain. A low point inside it
    # can descend to the table. Keep the 0.5 mm clearance outside that hole.
    above_base = (heights > .0005) | ((radii < .0099) & (heights >= 0))
    return bool(above_base.all() and heights.min() < .012 and heights.max() < .110
                and (radii < bore + .002).all())


def tilt(pose):
    return np.degrees(np.arccos(np.clip(1 - 2 * (pose[3]**2 + pose[4]**2), -1, 1)))
