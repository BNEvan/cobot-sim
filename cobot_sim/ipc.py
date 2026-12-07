"""Single-writer snapshots and ordered commands on the workstation's private tmpfs."""

import json
import os
import time
import uuid
from pathlib import Path

ROOT = Path(os.getenv("COBOT_IPC", f"/dev/shm/cobot-sim-{os.getuid()}"))


def setup():
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if ROOT.is_symlink() or ROOT.stat().st_uid != os.getuid() or ROOT.stat().st_mode & 0o077:
        raise PermissionError(f"Require a private directory, mode 0700: {ROOT}")
    return ROOT


def publish(key, data):
    dest = ROOT / key
    temp = dest.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False))
    temp.replace(dest)


def read(key):
    try:
        return json.loads((ROOT / key).read_text())
    except FileNotFoundError:
        return {}


def send(channel, **data):
    ident = f"{time.monotonic_ns()}-{uuid.uuid4().hex}"
    path = ROOT / f"{channel}-{ident}.cmd"
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)
    return ident


def drain(channel):
    for path in sorted(ROOT.glob(f"{channel}-*.cmd")):
        cmd = json.loads(path.read_text())
        path.unlink()
        yield cmd


def fresh(packet, seconds=0.2):
    return 0 <= time.monotonic() - packet.get("time", -1) < seconds
