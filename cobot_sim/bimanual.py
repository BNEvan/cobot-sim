"""Bounded differential IK for the two URDF chains, in the fixed base frame."""

from itertools import product
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from .assets import joint_pose, vector
from .workbench import TABLE_CENTER_M

DOWN = R.from_euler("xyz", [np.pi, 0, np.pi / 2])
TCP = np.array([0.0, 0.0, 0.125])
# Conservative bounds of the two stock collision meshes, relative to link6.
PALM = np.array(list(product([-0.065, 0.065], [-0.04, 0.04], [-0.0205, 0.0665])))
JAW = np.array(list(product([0.0, 0.0245], [-0.028, 0.028], [0.0634, 0.1401])))
LIMITS = {
    0: "", 1: "已到前后边界，反向推摇杆", 2: "已到左右边界，向本臂工作区回移",
    3: "已到高度上限，请下降", 4: "夹爪倾角达到 45° 限制，向下摆正夹爪",
    5: "双臂需保持至少 15 cm 间距，请分开双臂",
    6: "夹爪接近桌面，先上抬再调整角度",
    7: "逆解位置误差超过 3 mm，减小移动幅度",
    8: "逆解姿态误差超过 1.7°，减小转腕幅度",
    **{10 + n: f"第 {n} 关节到达限位，反向转腕或回移" for n in range(1, 7)},
}


def limited(v, maximum):
    return v / max(1.0, np.linalg.norm(v) / maximum)


class Chain:
    def __init__(self, root, side):
        self.side = side
        names = ["base_joint", "body_joint", side + "_base_joint"] + [f"{side}_joint{i}" for i in range(1, 7)]
        joints = [root.find(f"./joint[@name='{name}']") for name in names]
        self.origins = [joint_pose(j) for j in joints]
        self.axes = [vector(j.find("axis").get("xyz")) for j in joints[3:]]
        self.lo, self.hi = (
            np.array([float(j.find("limit").get(k)) for j in joints[3:]]) for k in ("lower", "upper")
        )
        self.sign = 1 if side == "fl" else -1
        # Mirror the work pose about the table centre, solve in each mounting frame.
        guess = [-0.31 * self.sign, 1.51, -0.95, 0.0, 1.025, -0.31 * self.sign]

        def error(q):
            p, r, _ = self.fk(q)
            return np.r_[p - [0.50, 0.22 * self.sign, 0.87], 0.13 * (r.inv() * DOWN).as_rotvec()]

        solution = least_squares(error, guess, bounds=(self.lo, self.hi))
        if np.linalg.norm(solution.fun) > 0.003:
            raise ValueError(f"{side} preparation pose unreachable")
        self.ready = solution.x

    def fk(self, q):
        p, r = np.zeros(3), R.identity()
        points, axes = [], []
        for i, (xyz, rot) in enumerate(self.origins):
            p += r.apply(xyz)
            r *= rot
            if i >= 3:
                axis = self.axes[i - 3]
                points.append(p.copy())
                axes.append(r.apply(axis))
                r *= R.from_rotvec(axis * q[i - 3])
        p = p + r.apply(TCP)
        return p, r, np.vstack((np.cross(axes, p - points).T, np.array(axes).T))

    def limit(self, p, r, gap, other):
        if not 0.36 <= p[0] <= 0.72:
            return 1
        if not -0.075 <= p[1] * self.sign <= 0.49:
            return 2
        if p[2] > 1.07:
            return 3
        if r.as_matrix()[2, 2] > -np.cos(np.pi / 4):
            return 4
        if np.linalg.norm(p - other) < 0.15:
            return 5
        jaw = JAW + [gap / 2, 0, 0]
        tool = np.vstack((PALM, jaw, jaw * [-1, 1, 1]))
        if (p + r.apply(tool - TCP))[:, 2].min() < TABLE_CENTER_M[2] + 0.001:
            return 6
        return 0

    def safe(self, p, r, gap, other):
        return self.limit(p, r, gap, other) == 0

    def evaluate(self, angles, point, orientation, goal, desired, gap, other):
        reason = self.limit(point, orientation, gap, other)
        if reason:
            return reason
        position_error = np.linalg.norm(point - goal) > 0.003
        rotation_error = (orientation.inv() * desired).magnitude() > 0.03
        if position_error or rotation_error:
            margin = np.minimum(angles - self.lo, self.hi - angles)
            if margin.min() <= 1e-6:
                return 11 + int(margin.argmin())
            return 7 if position_error else 8
        return 0

    def solve(self, q, p, r, goal, ori, jac, dt):
        err = np.r_[limited(goal - p, 0.012), limited((ori * r.inv()).as_rotvec(), 0.09)]
        w = np.array([1, 1, 1, 0.16, 0.16, 0.16])
        j = jac * w[:, None]
        dq = j.T @ np.linalg.solve(j @ j.T + 0.018**2 * np.eye(6), err * w)
        return np.clip(q + np.clip(dq, -2.0 * dt, 2.0 * dt), self.lo, self.hi)


class DualIK:
    def __init__(self, urdf):
        root = ET.parse(urdf).getroot()
        self.arms = [Chain(root, s) for s in ("fl", "fr")]
        self.reset()

    def reset(self):
        self.limits = [0, 0]
        self.refs = [None, None]
        self.released = [False, False]
        self.pickup = [False, False]
        self.last = [None, None]
        self.clutch = [None, None]

    def command(self, state, previous, pads, dt):
        measured = state.reshape(2, 7)
        target = previous.reshape(2, 7).copy()
        current = [arm.fk(row[:6]) for arm, row in zip(self.arms, measured)]
        positions = [item[0] for item in current]
        warnings = []
        self.limits = [0, 0]
        for i, (arm, pad) in enumerate(zip(self.arms, pads)):
            if not pad or not pad["enabled"]:
                self.refs[i] = None
                self.released[i] = True
                continue
            if not self.released[i]:
                continue
            # A slow render may span a whole release/press cycle.
            if self.clutch[i] != pad.get("clutch"):
                self.refs[i] = None
                self.clutch[i] = pad.get("clutch")
            p, r, j = current[i]
            q = R.from_quat(pad["quat"])
            if self.refs[i] is None:
                self.refs[i] = (q, r)
                self.pickup[i] = pad["kind"].startswith("joy")
                self.last[i] = pad["grip"]
                target[i, :6] = measured[i, :6]
                continue
            q0, r0 = self.refs[i]
            goal = p + np.array(pad["velocity"]) * dt
            if pad["imu"]:
                desired = R.from_rotvec((q0.inv() * q).as_rotvec() * pad["gain"]) * r0
                turn = (desired * r.inv()).as_rotvec()
            else:
                turn = np.array(pad["rotation"]) * pad["gain"] * dt * np.pi / 3
            ori = R.from_rotvec(limited(turn, dt * np.pi / 3)) * r
            gap = target[i, 6]
            request = 0.08 * (1 - pad["grip"])
            if abs(request - gap) < 0.006 or (request - gap) * (0.08 * (1 - self.last[i]) - gap) <= 0:
                self.pickup[i] = True
            self.last[i] = pad["grip"]
            if self.pickup[i]:
                gap += np.clip(request - gap, -0.16 * dt, 0.16 * dt)
            else:
                warnings.append(("左臂", "右臂")[i] + " · 扳机需匹配当前开度")
            candidate = arm.solve(measured[i, :6], p, r, goal, ori, j, dt)
            xyz, orientation, _ = arm.fk(candidate)
            clearance_gap = max(gap, measured[i, 6], target[i, 6])
            other = positions[1 - i]
            reason = arm.evaluate(candidate, xyz, orientation, goal, ori, clearance_gap, other)
            if reason:
                self.limits[i] = reason
                self.refs[i] = (q, r)
                warnings.append(("左臂", "右臂")[i] + " · " + LIMITS[reason])
                # A blocked tilt should not trap the operator against the table.
                # Retry pure translation, dropping only an unsafe downward component.
                # Apply the original safety checks to every alternative.
                adjusted = goal.copy()
                if reason == 6:
                    adjusted[2] = max(p[2], adjusted[2])
                if np.linalg.norm(adjusted - p) > 1e-8:
                    candidate = arm.solve(measured[i, :6], p, r, adjusted, r, j, dt)
                    xyz, orientation, _ = arm.fk(candidate)
                    if not arm.evaluate(candidate, xyz, orientation, adjusted, r, clearance_gap, other):
                        positions[i] = xyz
                        target[i] = np.r_[candidate, gap]
                        continue
                # Keep the last arm target. Permit an independent gripper command
                # only if the sweep is safe at both measured and held poses.
                held, held_r, _ = arm.fk(target[i, :6])
                if arm.safe(p, r, clearance_gap, other) and arm.safe(held, held_r, clearance_gap, other):
                    target[i, 6] = gap
                continue
            positions[i] = xyz
            target[i] = np.r_[candidate, gap]
        poses = [
            np.r_[p, r.as_quat()] for p, r, _ in (arm.fk(row[:6]) for arm, row in zip(self.arms, target))
        ]
        return target.ravel(), np.array(poses), warnings
