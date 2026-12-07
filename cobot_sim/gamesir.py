"""Opt-in G7 Pro wired and RF telemetry reader (user-space libusb).

Protocol reference: broroeror/gamesir-linux-tools, models/g7pro/protocol.py.
The kernel driver is reattached on release. No register or firmware writes.
"""

import ctypes as c
import ctypes.util
import os
import struct
import time
from pathlib import Path

from . import ipc


PRODUCTS = ("10a8", "10a7")


def receiver(pid="10a8"):
    if pid not in PRODUCTS:
        raise ValueError("Unsupported G7 Pro interface")
    for d in Path("/sys/bus/usb/devices").glob("*"):
        try:
            if (d / "idVendor").read_text().strip() != "3537" or (
                d / "idProduct"
            ).read_text().strip() != pid:
                continue
            bus, address = [int((d / s).read_text()) for s in ("busnum", "devnum")]
            yield f"/dev/bus/usb/{bus:03}/{address:03}"
        except OSError:
            continue


def decode(data):
    if len(data) != 64 or data[0] != 16 or data[3:5] != b"\x3c\xe0":
        return None
    raw = struct.unpack_from("<6h", data, 17)
    keys = [
        (55, 16, "NORTH"),
        (55, 32, "SOUTH"),
        (55, 64, "EAST"),
        (55, 128, "WEST"),
        (56, 1, "TL"),
        (56, 2, "TR"),
        (56, 64, "THUMBL"),
        (56, 128, "THUMBR"),
        (57, 8, "L4"),
        (57, 16, "R4"),
        (58, 1, "L5"),
        (58, 2, "R5"),
    ]
    sticks = dict(zip(("x", "y", "rx", "ry"), (x / 127.5 - 1 for x in data[5:9])))
    return dict(
        raw=list(raw),
        buttons=[key for pos, mask, key in keys if data[pos] & mask],
        axes=dict(**sticks, lt=data[12] / 255, rt=data[13] / 255),
    )


class Usb:
    def __init__(self):
        self.lib = lib = c.CDLL(ctypes.util.find_library("usb-1.0"))
        self.ctx = c.c_void_p()
        self.handle = None
        self.claimed = self.detached = False
        if lib.libusb_init(c.byref(self.ctx)):
            raise OSError("libusb init")
        lib.libusb_open_device_with_vid_pid.restype = c.c_void_p
        lib.libusb_get_bus_number.restype = c.c_uint8
        lib.libusb_get_device_address.restype = c.c_uint8
        lib.libusb_get_device.restype = c.c_void_p

    def open(self, pid="10a8"):
        devices = list(receiver(pid))
        if len(devices) != 1 or not os.access(devices[0], os.R_OK | os.W_OK):
            raise PermissionError(f"需要唯一的 3537:{pid} 设备及读写权限 {devices}")
        lib = self.lib
        self.handle = h = c.c_void_p(lib.libusb_open_device_with_vid_pid(self.ctx, 0x3537, int(pid, 16)))
        if not h:
            raise OSError(f"cannot open 3537:{pid}")
        dev = c.c_void_p(lib.libusb_get_device(h))
        if (
            devices[0]
            != f"/dev/bus/usb/{lib.libusb_get_bus_number(dev):03}/{lib.libusb_get_device_address(dev):03}"
        ):
            raise OSError("receiver changed")
        if lib.libusb_kernel_driver_active(h, 0) == 1:
            if lib.libusb_detach_kernel_driver(h, 0):
                raise OSError("cannot detach interface 0")
            self.detached = True
        if lib.libusb_claim_interface(h, 0):
            raise OSError("interface 0 busy")
        self.claimed = True
        self.next_request = self.sequence = 0

    def read(self):
        if time.monotonic() >= self.next_request:
            # Vendor telemetry heartbeat, not a register write or a mode change.
            self.sequence = self.sequence % 255 + 1
            heartbeat = bytes([15, 0, self.sequence, 2, 242, 0]).ljust(64, b"\0")
            sent = c.c_int()
            rc = self.lib.libusb_interrupt_transfer(self.handle, 2, heartbeat, 64, c.byref(sent), 100)
            if rc or sent.value != 64:
                raise OSError(f"telemetry heartbeat {rc}")
            self.next_request = time.monotonic() + 0.5
        buf = c.create_string_buffer(64)
        n = c.c_int()
        rc = self.lib.libusb_interrupt_transfer(self.handle, 0x82, buf, 64, c.byref(n), 20)
        if rc == -7:
            return None
        if rc:
            raise OSError(f"USB interrupt {rc}")
        return decode(buf.raw[: n.value])

    def close(self):
        lib = self.lib
        rc = 0
        if self.handle:
            if self.claimed:
                lib.libusb_release_interface(self.handle, 0)
            if self.detached:
                rc = lib.libusb_attach_kernel_driver(self.handle, 0)
            lib.libusb_close(self.handle)
        lib.libusb_exit(self.ctx)
        if rc:
            raise OSError(f"xpad reattach failed ({rc}), please reconnect receiver")


def run(probe=0, pid="10a8"):
    import json
    import signal

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    ipc.setup()
    usb = Usb()
    count = 0
    latest = None
    stats = {}
    keys = set()
    start = last = time.monotonic()
    try:
        usb.open(pid)
        while not probe or time.monotonic() - start < probe:
            sample = usb.read()
            now = time.monotonic()
            if sample:
                count += 1
                latest = sample
                if probe:
                    keys.update(sample["buttons"])
                    for name, v in {
                        **sample["axes"],
                        **dict(zip(("gx", "gy", "gz", "ax", "ay", "az"), sample["raw"])),
                    }.items():
                        lo, hi = stats.get(name, (v, v))
                        stats[name] = [min(lo, v), max(hi, v)]
                if not probe and now - last >= 0.004:
                    ipc.publish("rf", dict(sample, time=now, pid=pid, session=start))
                    last = now
            if now - start > 3 and not count:
                break
    except KeyboardInterrupt:
        pass
    finally:
        usb.close()
    if probe:
        print(json.dumps(dict(telemetry_frames=count, last=latest, limits=stats, buttons=sorted(keys))))
    if not count:
        raise RuntimeError("没有收到 0x10/E0 六轴遥测，检查接收器连接及固件模式")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=float, default=0)
    group = parser.add_mutually_exclusive_group(required=True)
    for product in PRODUCTS:
        group.add_argument("--claim-" + product, action="store_const", dest="pid", const=product)
    args = parser.parse_args()
    run(args.probe, args.pid)
