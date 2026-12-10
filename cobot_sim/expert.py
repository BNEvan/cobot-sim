"""Plan bounded joint-space waypoints for the scripted tabletop transfers."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .assets import joint_pose, vector
from .duck_grip import GRASP_HEIGHT, HOLD_GAP, pad_clearance, table_edge_error
from .task import TCP_OFFSET, TABLE_Z
from .workbench import CUP_HEIGHT


class CubeExpert:
    def __init__(self, urdf: Path, start, goal, start_command, fps, *, over_cup=False):
        root = ET.parse(urdf).getroot()
        names = ["base_joint", "body_joint", "fl_base_joint"] + [f"fl_joint{i}" for i in range(1, 7)]
        joints = [root.find(f"./joint[@name='{name}']") for name in names]
        self.origins = [joint_pose(joint) for joint in joints]
        self.axes = [vector(joint.find("axis").get("xyz")) for joint in joints[3:]]
        lower = np.array([float(joint.find("limit").get("lower")) for joint in joints[3:]])
        upper = np.array([float(joint.find("limit").get("upper")) for joint in joints[3:]])
        self.lower, self.upper = lower + 1e-5, upper - 1e-5
        self.reference = Rotation.from_euler("xyz", [np.pi, 0., np.pi / 2])
        self.phases = []
        self.phase = 0
        self.elapsed = 0
        self.fps = fps
        previous = np.asarray(start_command, dtype=np.float64).copy()
        # A tall cup requires the wrist to tilt slightly at the upper waypoints.
        self.over_cup = over_cup
        clearance = CUP_HEIGHT + .047 if over_cup else .072
        release = CUP_HEIGHT + .018 if over_cup else .008
        grip = HOLD_GAP if over_cup else .008
        pickup = np.r_[start[:2], TABLE_Z + GRASP_HEIGHT] if over_cup else start + [0, 0, .002]
        poses = [
            (start + [0, 0, .072], .075), (pickup, .075),
            (pickup, grip), (start + [0, 0, clearance], grip),
            (goal + [0, 0, clearance], grip), (goal + [0, 0, release], grip),
            (goal + [0, 0, release], .075), (goal + [0, 0, clearance], .075),
        ]
        for point, gap in poses:
            target = previous.copy()
            target[:6] = self.solve(point, previous[:6])
            target[6] = gap
            delta = float(np.max(np.abs(target[:6] - previous[:6])))
            # Fixed, smooth reference timing. Include settling time before closing or lifting.
            duration = max(.40, delta / .42)
            self.phases.append((previous, target, int(np.ceil(duration * fps)), int(np.ceil(.35 * fps))))
            previous = target

    def forward(self, angles):
        point = np.zeros(3)
        orientation = Rotation.identity()
        for i, (xyz, rotation) in enumerate(self.origins):
            point += orientation.apply(xyz)
            orientation *= rotation
            if i >= 3:
                orientation *= Rotation.from_rotvec(self.axes[i - 3] * angles[i - 3])
        return point + orientation.apply(TCP_OFFSET), orientation

    def solve(self, point, initial):
        def residual(angles):
            xyz, orientation = self.forward(angles)
            error = (table_edge_error(orientation, angles[5], xyz[2] - TABLE_Z) if self.over_cup
                     else .13 * (orientation.inv() * self.reference).as_rotvec())
            return np.r_[xyz - point, error]
        solution = least_squares(residual, np.clip(initial, self.lower, self.upper),
                                 bounds=(self.lower, self.upper), max_nfev=75)
        if self.over_cup:
            xyz, actual = self.forward(solution.x)
            outside = (np.linalg.norm(solution.fun[:3]) > .003 or (actual.inv() * self.reference).magnitude() > .6
                       or pad_clearance(actual, xyz[2] - TABLE_Z) < .001)
        else:
            outside = np.linalg.norm(solution.fun) > .009
        if outside:
            raise ValueError(f"Expert waypoint outside the bounded workspace: {point.tolist()}")
        return solution.x

    def next(self):
        start, target, motion, dwell = self.phases[self.phase]
        self.elapsed += 1
        weight = min(self.elapsed / motion, 1.)
        weight = weight * weight * (3. - 2. * weight)
        result = start + weight * (target - start)
        if self.elapsed >= motion + dwell and self.phase + 1 < len(self.phases):
            self.phase += 1
            self.elapsed = 0
        return result
