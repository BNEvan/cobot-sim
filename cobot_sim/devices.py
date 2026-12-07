"""Read controller nodes only. Probe with python -m cobot_sim.devices."""

import argparse
import hashlib
import json
import os
import select
import struct
import time
from pathlib import Path

import numpy as np
from evdev import InputDevice
from evdev import ecodes as E

from . import ipc
from .pads import Pad, mapping

PROFILES = Path("runs/controllers")
NAMES = {304: "SOUTH", 305: "EAST", 307: "NORTH", 308: "WEST"}
AXES = {0: "x", 1: "y", 2: "lt", 3: "rx", 4: "ry", 5: "rt", 16: "hatx", 17: "haty"}


def g7_sample(report):
    # 3537:109c RF telemetry. Experimental scales from gamesir-native-linux
    # src/gs_protocol.c and docs/STEAM_ACCEL_EXTENSION.md. Never send USB commands.
    if len(report) != 64 or report[0] != 16 or report[3:5] != b"\x3c\xe0":
        return None
    raw = np.array(struct.unpack_from("<6h", report, 17))
    return rf_units(raw)


def rf_units(raw):
    # Map right/up/back (SDL) into the forward/left/up robot frame.
    return np.deg2rad(raw[[2, 0, 1]] * [-0.07, -0.07, 0.07]), raw[[5, 3, 4]] * [-1, -1, 1] / 8192.0


def attr(base, name):
    path = base / name
    return path.read_text().strip() if path.is_file() else ""


def nodes():
    for path in sorted(Path("/sys/class/input").glob("event*")):
        d = path / "device"
        try:
            vid, pid, bus = [int(attr(d, "id/" + key), 16) for key in ("vendor", "product", "bustype")]
            name, uniq, phys = (attr(d, key) for key in ("name", "uniq", "phys"))
        except (OSError, ValueError):
            continue
        label = name.lower()
        if "keyboard" in label or "mouse" in label:
            continue
        if vid == 0x057E and pid in (0x2006, 0x2007):
            kind = "joyL" if pid == 0x2006 else "joyR"
        elif (vid == 0x3537 and pid in (0x109B, 0x109C, 0x10A8, 0x10A7, 0x1022)) or "g7 pro" in label:
            kind = "g7"
        elif "x-box" in label or "xbox" in label or "x-pad" in label:
            kind = "xbox"
        else:
            continue
        identity = uniq or phys.split("/input")[0] or str(d.resolve().parent)
        uid = f"{vid:04x}-{pid:04x}-" + hashlib.sha256(identity.encode()).hexdigest()[:12]
        node = "/dev/input/" + path.name
        imu = "imu" in label or "motion sensor" in label
        rule = (
            f'SUBSYSTEM=="input", KERNEL=="event*", ATTRS{{id/vendor}}=="{vid:04x}", '
            f'ATTRS{{id/product}}=="{pid:04x}", ATTRS{{name}}=="{name}", TAG+="uaccess"'
        )
        yield dict(
            id=uid,
            kind=kind,
            name=name,
            imu=imu,
            node=node,
            vid=f"{vid:04x}",
            pid=f"{pid:04x}",
            bus={3: "USB", 5: "Bluetooth"}.get(bus, str(bus)),
            readable=os.access(node, os.R_OK),
            rule=rule,
        )
    for path in Path("/sys/class/hidraw").glob("hidraw*"):
        try:
            if "HID_ID=0003:00003537:0000109C" not in attr(path, "device/uevent"):
                continue
        except OSError:
            continue
        node = "/dev/" + path.name
        yield dict(
            id="g7raw",
            kind="g7",
            imu=True,
            name="G7 Pro RF HID",
            node=node,
            vid="3537",
            pid="109c",
            bus="USB",
            readable=os.access(node, os.R_OK),
            rule='SUBSYSTEM=="hidraw", ATTRS{idVendor}=="3537", ATTRS{idProduct}=="109c", TAG+="uaccess"',
        )


def key_name(code):
    name = NAMES.get(code, E.BTN.get(code, str(code)))
    return (name if isinstance(name, str) else name[0]).removeprefix("BTN_")


class Reader:
    def __init__(self, node, pad):
        self.info, self.pad = node, pad
        self.raw = node["id"] == "g7raw"
        self.ticks = None
        self.stamp = 0.0
        if self.raw:
            self.fd = os.open(node["node"], os.O_RDONLY | os.O_NONBLOCK)
            return
        self.device = InputDevice(node["node"])
        self.fd = self.device.fd
        caps = self.device.capabilities()
        self.axes = dict(caps.get(E.EV_ABS, []))
        self.values = {k: a.value for k, a in self.axes.items()}
        node["axes"] = {k: [a.min, a.max, a.resolution] for k, a in self.axes.items()}
        node["buttons"] = [key_name(k) for k in caps.get(E.EV_KEY, [])]
        if node["imu"]:
            if any(k not in self.axes or self.axes[k].resolution <= 0 for k in range(6)):
                self.close()
                raise ValueError("缺少完整六轴或单位，不能校准")
        else:
            self.pad.keys.update(key_name(k) for k in self.device.active_keys())
            self.update_axes()

    def close(self):
        if self.raw:
            os.close(self.fd)
        else:
            self.device.close()

    def update_axes(self):
        joy = self.pad.kind.startswith("joy")
        # Generic HID uses Z/Rz for the right stick and Brake/Gas for LT/RT.
        # XInput instead exposes the right stick on Rx/Ry and triggers on Z/Rz.
        hid_stick = (self.pad.kind == "g7" and self.info["pid"] == "1022"
                     and {E.ABS_BRAKE, E.ABS_GAS}.issubset(self.axes))
        for k, value in self.values.items():
            name = AXES.get(k)
            if hid_stick and k in (E.ABS_Z, E.ABS_RZ):
                name = "rx" if k == E.ABS_Z else "ry"
            if k in (E.ABS_BRAKE, E.ABS_GAS):
                name = "lt" if k == E.ABS_BRAKE else "rt"
            if not name:
                continue
            if joy and name in ("rx", "ry"):
                name = name[-1]
            a = self.axes[k]
            v = (value - a.min) / max(1, a.max - a.min)
            self.pad.raw[name] = v if name in ("lt", "rt") else 2 * v - 1

    def poll(self):
        if self.raw:
            data = os.read(self.fd, 64)
            if not data:
                raise OSError("HID 断开")
            sample = g7_sample(data)
            if sample:
                now = time.monotonic()
                self.pad.motion_sample(now, *sample, now)
            return
        for e in self.device.read():
            if e.type == E.EV_ABS:
                self.values[e.code] = e.value
            elif e.type == E.EV_KEY:
                key = key_name(e.code)
                if e.value:
                    self.pad.keys.add(key)
                else:
                    self.pad.keys.discard(key)
            elif e.type == E.EV_MSC and e.code == E.MSC_TIMESTAMP:
                if self.ticks is not None:
                    self.stamp += ((e.value - self.ticks) & 0xFFFFFFFF) * 1e-6
                self.ticks = e.value
            elif e.type == E.EV_SYN and e.code == E.SYN_DROPPED:
                raise OSError("输入溢出，重新连接")
            elif e.type == E.EV_SYN and e.code == E.SYN_REPORT:
                if self.info["imu"]:
                    v = np.array([self.values[k] / self.axes[k].resolution for k in range(6)])
                    self.pad.motion_sample(
                        e.timestamp() if self.ticks is None else self.stamp,
                        np.deg2rad(v[3:]),
                        v[:3],
                        time.monotonic(),
                    )
                else:
                    self.update_axes()


class Hub:
    def __init__(self):
        self.readers = {}
        self.pads = {}
        self.nodes = []
        self.message = ""
        self.generation = time.monotonic_ns()
        self.signature = None
        self.invalid = set()
        self.rf_session = None

    def close(self):
        for reader in self.readers.values():
            reader.close()
        self.readers.clear()

    def scan(self):
        info = list(nodes())
        sample = ipc.read("rf")
        pid = sample.get("pid", "10a8")
        if (pid in ("10a7", "10a8") and ipc.fresh(sample)
                and not any(n["pid"] == pid for n in info)):
            wired = pid == "10a7"
            info.append(
                dict(
                    id="3537-10a7-usb" if wired else "3537-10a8-rf",
                    node="rf",
                    session=sample.get("session"),
                    name="G7 Pro · USB" if wired else "G7 Pro · 2.4 GHz",
                    kind="g7",
                    pid=pid,
                    vid="3537",
                    bus="USB" if wired else "RF",
                    imu=False,
                    readable=True,
                )
            )
        signature = [(n["node"], n["id"], n["readable"], n["imu"], n.get("session")) for n in info]
        if signature == self.signature and not self.invalid:
            return
        # A receiver changing mode must not discard an independent Xbox binding
        # or close both streams of an unrelated Bluetooth Joy-Con.
        keep = set()
        if self.signature is not None:
            for uid, pad in self.pads.items():
                if uid in self.invalid:
                    continue
                before = [row for row in self.signature if row[1] == uid]
                after = [row for row in signature if row[1] == uid]
                # A G7 telemetry stream has no evdev reader. Preserve it only
                # while the same USB claim is live, even across Joy-Con hotplug.
                if pad.kind == "g7":
                    if before == after and len(after) == 1 and after[0][0] == "rf":
                        keep.add(uid)
                    continue
                readers = [r for r in self.readers.values() if r.pad is pad]
                required = {False} if pad.kind == "xbox" else {False, True}
                if (before == after and len(before) == len(readers) == len(required)
                        and {r.info["imu"] for r in readers} == required):
                    keep.add(uid)
        if any(p.slot and uid not in keep for uid, p in self.pads.items()):
            self.generation += 1
        self.signature = signature
        self.invalid.clear()
        self.rf_session = sample.get("session")
        for fd, reader in list(self.readers.items()):
            if reader.pad.uid not in keep:
                reader.close()
                del self.readers[fd]
        self.pads = {uid: self.pads[uid] for uid in self.pads if uid in keep}
        original = {r.info["node"]: r.info for r in self.readers.values()}
        for i, n in enumerate(info):
            if n["id"] in keep and n["node"] in original:
                info[i] = original[n["node"]]
        self.nodes = info
        for n in sorted(info, key=lambda x: (x["imu"], x["id"] == "g7raw")):
            if not n["readable"] or n["id"] in keep:
                continue
            uid = n["id"]
            if n["imu"] and uid not in self.pads:
                matches = [p.uid for p in self.pads.values() if p.kind == n["kind"]]
                if len(matches) != 1:
                    n["error"] = "无法匹配按键节点"
                    continue
                uid = matches[0]
            if n["id"] == "g7raw" and any(
                r.pad.uid == uid and r.info["imu"] and not r.raw for r in self.readers.values()
            ):
                continue
            profile = PROFILES / (uid + ".json")
            try:
                if uid not in self.pads:
                    pad = Pad(uid, n["kind"], json.loads(profile.read_text()) if profile.exists() else {})
                else:
                    pad = self.pads[uid]
                if n["node"] == "rf":
                    self.pads[uid] = pad
                    continue
                reader = Reader(n, pad)
            except (OSError, ValueError) as exc:
                n["error"] = str(exc)
                continue
            self.pads[uid] = pad
            self.readers[reader.fd] = reader

    def command(self, cmd):
        p = self.pads[cmd["id"]]
        what = cmd["op"]
        if what == "bind":
            slot = cmd["slot"]
            if slot not in ("left", "right", "single", ""):
                raise ValueError("绑定无效")
            for other in self.pads.values():
                if other is p or slot and (slot == "single" or other.slot in (slot, "single")):
                    other.slot = ""
                    other.blocked = True
            p.slot = slot
            self.generation += 1
        elif what == "settings":
            gain, dead = float(cmd["gain"]), float(cmd["dead"])
            keys = cmd["keys"]
            if not (
                0.05 <= gain <= 2
                and 0.01 <= dead <= 0.4
                and isinstance(keys, dict)
                and keys.keys() == mapping(p.kind).keys()
                and all(isinstance(x, str) and x for x in keys.values())
                and len(set(keys.values())) == len(keys)
            ):
                raise ValueError("检查增益、死区与按键冲突")
            p.profile.update(gain=gain, dead=dead, keys=keys)
            p.revision += 1
            p.blocked = True
        else:
            p.calibrate(what)
        if what in ("settings", "range"):
            PROFILES.mkdir(parents=True, exist_ok=True)
            dst = PROFILES / (p.uid + ".json")
            p.profile["version"] = time.time_ns()
            dst.with_suffix(".tmp").write_text(json.dumps(p.profile))
            dst.with_suffix(".tmp").replace(dst)
        self.message = ""

    def run(self, seconds=None):
        began = last_rate = time.monotonic()
        scan = publish = 0.0
        while True:
            now = time.monotonic()
            if now >= scan:
                self.scan()
                scan = now + 1
            if "3537-10a8-rf" in self.pads or "3537-10a7-usb" in self.pads:
                sample = ipc.read("rf")
                uid = {"10a8": "3537-10a8-rf", "10a7": "3537-10a7-usb"}.get(sample.get("pid", "10a8"))
                rf = self.pads.get(uid)
                if rf and ipc.fresh(sample) and sample.get("session") != self.rf_session:
                    self.scan()
                    continue
                if rf and ipc.fresh(sample) and sample["time"] > rf.last_motion:
                    rf.raw, rf.keys = sample["axes"], set(sample["buttons"])
                    v = np.array(sample["raw"])
                    rf.motion_sample(sample["time"], *rf_units(v), sample["time"])
            if now >= publish:
                if seconds is None:
                    for cmd in ipc.drain("pad"):
                        try:
                            self.command(cmd)
                        except (KeyError, TypeError, ValueError, OSError) as exc:
                            self.message = str(exc)
                if now - last_rate >= 1:
                    for p in self.pads.values():
                        p.rate = round(p.received / (now - last_rate), 1)
                        p.received = 0
                    last_rate = now
                state = dict(
                    time=now,
                    generation=str(self.generation),
                    nodes=self.nodes,
                    devices=[p.state(now) for p in self.pads.values()],
                    message=self.message,
                )
                if seconds is None:
                    ipc.publish("pads", state)
                elif now - began >= seconds:
                    print(json.dumps(state, indent=2, ensure_ascii=False))
                    return
                publish = now + 0.01
            for fd in select.select(list(self.readers), [], [], 0.003)[0]:
                try:
                    self.readers[fd].poll()
                except BlockingIOError:
                    pass
                except OSError:
                    self.invalid.add(self.readers[fd].pad.uid)
                    scan = 0
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", action="store_true")
    parser.add_argument("--seconds", type=float, default=3)
    args = parser.parse_args()
    if args.service:
        ipc.setup()
    hub = Hub()
    try:
        hub.run(None if args.service else args.seconds)
    finally:
        hub.close()
