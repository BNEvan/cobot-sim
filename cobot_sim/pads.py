"""Gamepad calibration and Cartesian input. No Kit, GPU or ROS dependency."""

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation as R


def mapping(kind):
    if kind.startswith("joy"):
        left = kind == "joyL"
        return dict(
            enable="TL" if left else "TR",
            grip="TL2" if left else "TR2",
            fine="DPAD_LEFT" if left else "WEST",
            mode="THUMBL" if left else "THUMBR",
        )
    return dict(enable="TL", grip="rt", fine="TR", zero="THUMBR", switch="WEST")


class Mahony:
    """Quaternion in xyzw order. Input angular velocity in rad/s, accel in g."""

    def __init__(self):
        self.q = R.identity()
        self.bias = np.zeros(3)
        self.integral = np.zeros(3)
        self.last = None

    def step(self, timestamp, gyro, accel):
        prev, self.last = self.last, timestamp
        if prev is None or not 0 < timestamp - prev < 0.2:
            self.integral[:] = 0
            return
        dt = timestamp - prev
        omega = np.array(gyro) - self.bias
        norm = np.linalg.norm(accel)
        if 0.88 < norm < 1.12:
            gravity = self.q.inv().apply([0, 0, 1])
            error = np.cross(np.asarray(accel) / norm, gravity)
            # Gravity cannot observe heading. A tilt correction accumulated in
            # body coordinates must not become a persistent yaw rate after a turn.
            self.integral *= np.exp(-dt / 8.0)
            if np.linalg.norm(omega) < 0.15:
                self.integral += 0.025 * dt * error
            self.integral -= gravity * np.dot(gravity, self.integral)
            self.integral /= max(1.0, np.linalg.norm(self.integral) / 0.015)
            if np.linalg.norm(omega) < 0.007:
                omega[:] = 0
            omega += 1.8 * error + self.integral
        self.q *= R.from_rotvec(omega * dt)


@dataclass
class Pad:
    uid: str
    kind: str
    profile: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    keys: set = field(default_factory=set)
    filter: Mahony = field(default_factory=Mahony)
    gyro: list = field(default_factory=list)
    accel: list = field(default_factory=list)
    note: str = ""
    slot: str = ""
    phase: str = ""
    imu_ready: bool = False
    neutral: R | None = None
    z_mode: bool = False
    blocked: bool = True
    revision: int = 0
    clutch: int = 0
    last_motion: float = -1
    fine: bool = False
    old: set = field(default_factory=set)
    press: float | None = None
    samples: list = field(default_factory=list)
    start: float = 0.0
    rate: float = 0.0
    received: int = 0

    def __post_init__(self):
        self.profile.setdefault("keys", mapping(self.kind))
        self.profile.setdefault("gain", 1.0)
        self.profile.setdefault("dead", 0.05)

    @property
    def motion(self):
        return self.kind != "xbox" and not self.profile.get("sticks_only", False)

    def calibrate(self, command):
        self.blocked = True
        self.revision += 1
        self.note = ""
        if command == "center":
            self.center = self.raw.copy()
            self.lo, self.hi = self.raw.copy(), self.raw.copy()
            self.phase = "range"
        elif command == "range":
            if self.phase != "range":
                raise ValueError("请先松开摇杆和扳机，采集中心")
            axes = ["x", "y"] if self.kind.startswith("joy") else ["x", "y", "rx", "ry", "lt", "rt"]
            for k in axes:
                c = self.center.get(k, 0)
                if self.hi.get(k, 0) - c < 0.45 or (k not in ("lt", "rt") and c - self.lo.get(k, 0) < 0.45):
                    raise ValueError(f"{k} 行程不足，请转满摇杆并扣完两个扳机")
            self.profile["range"] = {k: [self.lo[k], self.center[k], self.hi[k]] for k in axes}
            self.phase = ""
            self.note = "量程已保存"
        elif command == "bias" and self.motion:
            self.imu_ready = False
            self.neutral = None
            self.samples.clear()
            self.phase = "bias"
            self.start = time.monotonic()
        elif command == "zero" and self.imu_ready:
            self.neutral = self.filter.q
            self.note = "已设握持参考"
        else:
            raise ValueError("请检查六轴输入并先完成静置校准")

    def motion_sample(self, stamp, gyro, accel, now):
        if not np.isfinite([*gyro, *accel, stamp]).all():
            return
        if now - self.last_motion > 0.2 and self.last_motion >= 0:
            self.blocked = True
            self.imu_ready = False
            self.neutral = None
            self.note = "六轴采样中断，请重新静置校准并握持归零"
            self.samples.clear()
            self.revision += 1
        self.last_motion = now
        self.gyro, self.accel = list(gyro), list(accel)
        self.received += 1
        self.filter.step(stamp, gyro, accel)
        if self.phase != "bias":
            return
        if np.linalg.norm(gyro) > 0.12 or abs(np.linalg.norm(accel) - 1) > 0.12:
            self.samples.clear()
            self.note = "请静置，检查加速度量程"
            return
        if not self.samples:
            self.start = now
        self.samples.append([*gyro, *accel])
        if now - self.start >= 5:
            data = np.array(self.samples)
            self.samples.clear()
            if len(data) < 100 or data.std(axis=0).max() > 0.025:
                self.note = "采样不足或手柄移动，重新计时"
                return
            self.filter.bias = data[:, :3].mean(axis=0)
            self.filter.integral[:] = 0
            self.filter.q = R.align_vectors([0.0, 0.0, 1.0], data[:, 3:].mean(axis=0))[0]
            self.imu_ready = True
            self.phase = ""
            self.note = "零偏已校准，请自然握持归零"

    def axis(self, k):
        v = self.raw.get(k, 0.0)
        trigger = k in ("lt", "rt")
        lo, c, hi = self.profile.get("range", {}).get(k, [0 if trigger else -1, 0, 1])
        v = (v - c) / max(0.001, hi - c if v >= c else c - lo)
        dead = self.profile["dead"]
        return (
            float(np.sign(v) * np.clip((abs(v) - dead) / (1 - dead), 0, 1)) if not trigger or v > 0 else 0.0
        )

    def state(self, now):
        if self.phase == "range":
            for k, v in self.raw.items():
                self.lo[k] = min(self.lo.get(k, v), v)
                self.hi[k] = max(self.hi.get(k, v), v)
        m = self.profile["keys"]
        down = {name for name, key in m.items() if key in self.keys}
        rising = down - self.old
        if "enable" in rising:
            self.clutch += 1
        if "mode" in rising:
            self.press = now
        if self.press is not None:
            if now - self.press >= 0.65:
                if self.imu_ready:
                    self.calibrate("zero")
                self.press = None
            elif "mode" not in down:
                self.z_mode = not self.z_mode
                self.press = None
        if "zero" in rising and self.imu_ready:
            self.calibrate("zero")
        if "fine" in rising and self.kind.startswith("joy"):
            self.fine = not self.fine
        if "switch" in rising and self.slot == "single":
            self.profile["side"] = 1 - self.profile.get("side", 0)
            self.blocked = True
        self.old = down
        ready = bool(
            self.profile.get("range")
            and not self.phase
            and (
                not self.motion
                or self.imu_ready
                and self.neutral is not None
                and now - self.last_motion < 0.2
            )
        )
        pending = ""
        if self.motion and now - self.last_motion >= 0.2:
            pending = "六轴无信号，检查连接和 IMU 权限"
        elif self.phase == "range":
            pending = "转满摇杆后点② 保存满行程"
        elif self.phase == "bias":
            pending = "正在采集零偏，请保持静止"
        elif not self.profile.get("range"):
            pending = "请先采中心并保存满行程"
        elif self.motion and not self.imu_ready:
            pending = "请点③ 静置 5 秒"
        elif self.motion and self.neutral is None:
            pending = "请自然握持后点④ 握持归零"
        if not ready:
            self.blocked = True
        elif "enable" not in down:
            self.blocked = False
        fine = self.fine if self.kind.startswith("joy") else "fine" in down
        v = np.array(
            [
                0 if self.z_mode else -self.axis("y"),
                -self.axis("x"),
                -self.axis("y") if self.z_mode else -self.axis("ry"),
            ]
        )
        v /= max(1.0, np.linalg.norm(v))
        q = (self.neutral.inv() * self.filter.q if self.neutral else self.filter.q).as_quat()
        # Forward, left, up in the robot frame. Switch reports canonicalized motion axes.
        yaw = -self.axis("rx")
        rx = self.raw.get("hatx", 0) or int("DPAD_RIGHT" in self.keys) - int("DPAD_LEFT" in self.keys)
        ry = self.raw.get("haty", 0) or int("DPAD_DOWN" in self.keys) - int("DPAD_UP" in self.keys)
        return dict(
            id=self.uid,
            kind=self.kind,
            slot=self.slot,
            side=self.profile.get("side", 0),
            ready=ready,
            pending=pending,
            enabled=not self.blocked and "enable" in down,
            revision=self.revision,
            clutch=self.clutch,
            profile=self.profile,
            phase=self.phase,
            note=self.note,
            progress=min(5, now - self.start) if self.phase == "bias" and self.samples else 0,
            velocity=(v * (0.03 if fine else 0.12)).tolist(),
            imu=self.motion,
            quat=q.tolist(),
            rotation=[rx, ry, yaw],
            gain=self.profile["gain"] * (0.3 if fine else 1),
            grip=self.axis(m["grip"]) if m["grip"] in ("lt", "rt") else float("grip" in down),
            gyro=self.gyro,
            accel=self.accel,
            bias=self.filter.bias.tolist(),
            hz=self.rate,
            fresh=now - self.last_motion < 0.2,
            z_mode=self.z_mode,
            axes=self.raw,
            buttons=sorted(self.keys),
        )


def bound(pads):
    result = [None, None]
    for p in pads:
        if p["slot"]:
            side = p["side"] if p["slot"] == "single" else int(p["slot"] == "right")
            result[side] = p
    return result
