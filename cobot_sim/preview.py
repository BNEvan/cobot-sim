"""Double-buffered tmpfs frame exchange, independent MJPEG encoder and RTX reviews."""

from collections import deque
import mmap
import struct
import time
from pathlib import Path

import numpy as np

from . import ipc
from .cameras import REVIEW_CAMERAS
from .policy import CAMERAS

HEADER = struct.Struct("<QII d")


class Frames:
    """Single writer, readers retry on sequence changes. No RGB through HTTP/JSON."""

    def __init__(self):
        self.maps = {}

    def put(self, name, rgb):
        h, w, c = rgb.shape
        assert c == 3 and rgb.dtype == np.uint8
        if name not in self.maps:
            path = ipc.ROOT / (name + ".rgb")
            with path.with_suffix(".new").open("w+b") as fp:
                fp.truncate(HEADER.size + 2 * rgb.nbytes)
                self.maps[name] = mmap.mmap(fp.fileno(), 0)
                Path(fp.name).replace(path)
        mem = self.maps[name]
        n = HEADER.unpack_from(mem)[0] + 1
        pos = HEADER.size + (n % 2) * rgb.nbytes
        mem[pos : pos + rgb.nbytes] = rgb.tobytes()
        HEADER.pack_into(mem, 0, n, h, w, time.monotonic())

    def drop(self, names):
        for name in names:
            if name in self.maps:
                self.maps.pop(name).close()
                (ipc.ROOT / (name + ".rgb")).unlink(missing_ok=True)

    def close(self):
        self.drop(list(self.maps))


def get(name, previous=0):
    try:
        with (
            (ipc.ROOT / (name + ".rgb")).open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as b,
        ):
            n, h, w, t = HEADER.unpack_from(b)
            if not n or t == previous or len(b) != HEADER.size + 6 * h * w:
                return
            pos = HEADER.size + (n % 2) * h * w * 3
            data = b[pos : pos + h * w * 3]
            if HEADER.unpack_from(b)[0] == n:
                return t, np.frombuffer(data, np.uint8).reshape(h, w, 3)
    except FileNotFoundError:
        return


def encode():
    import cv2

    ipc.setup()
    last, images = {}, {}

    def emit(key, image):
        ok, buf = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            dest = ipc.ROOT / (key + ".jpg")
            dest.with_suffix(".part").write_bytes(buf.tobytes())
            dest.with_suffix(".part").replace(dest)

    while True:
        changed = set()
        for name in CAMERAS + REVIEW_CAMERAS:
            if not (ipc.ROOT / (name + ".rgb")).exists():
                images.pop(name, None)
                last.pop(name, None)
                (ipc.ROOT / (name + ".jpg")).unlink(missing_ok=True)
                continue
            item = get(name, last.get(name))
            if item:
                last[name], images[name] = item
                emit(name, images[name])
                changed.add(name)
        for key, names in (
            ("three", (CAMERAS[1], CAMERAS[0], CAMERAS[2])),
            ("six", (*REVIEW_CAMERAS[1:4], REVIEW_CAMERAS[0], CAMERAS[0], REVIEW_CAMERAS[4])),
        ):
            if not all(k in images for k in names):
                (ipc.ROOT / (key + ".jpg")).unlink(missing_ok=True)
            elif changed.intersection(names if key == "three" else REVIEW_CAMERAS):
                tiles = [cv2.resize(images[k], (400, 300), interpolation=cv2.INTER_AREA) for k in names]
                emit(key, np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]))
        time.sleep(0.055)


def gpu():
    import subprocess

    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if out.returncode:
            return {"error": (out.stdout + out.stderr).strip()[:240]}
        free, total, load = map(int, out.stdout.splitlines()[0].split(","))
        return dict(free=free, total=total, load=load)
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as e:
        return dict(error=str(e))


class Reviews:
    """Only the Kit main thread creates or destroys Replicator render products."""

    def __init__(self, frames, output):
        self.frames, self.output = frames, output
        self.products = {}
        self.paths = None
        self.next = 0
        self.warning = ""
        self.record = None
        self.settings = {}
        self.deadlines = {}
        self.captures = {}
        self.due = []

    def close(self):
        for rp, ann in self.products.values():
            for release in (
                lambda: rp.hydra_texture.set_updates_enabled(False),
                lambda: ann.detach([rp.path]),
                rp.destroy,
            ):
                try:
                    release()
                except Exception as exc:
                    self.warning = str(exc)
        self.products.clear()
        self.settings.clear()
        self.deadlines.clear()
        self.captures.clear()
        self.due.clear()
        self.frames.drop(REVIEW_CAMERAS)
        if self.record is not None:
            self.record.close()
            self.record = None

    def configure(self, on, width=320, hz=5, record=False, cameras=None):
        self.warning = ""
        self.close()
        if not on:
            return
        if gpu().get("free", 0) < 1536:
            self.warning = "显存余量不足 1536 MiB 或无法读取，观察相机未开启"
            return
        import omni.replicator.core as rep
        import omni.usd

        from .cameras import author_review_cameras

        try:
            if not self.paths:
                self.paths = author_review_cameras(omni.usd.get_context().get_stage(), 320, 240)
            self.settings = (
                {k: dict(width=width, hz=hz, record=record) for k in REVIEW_CAMERAS}
                if cameras is None
                else {k: dict(v) for k, v in cameras.items()}
            )
            self.next = 0
            for name, path in self.paths.items():
                if name not in self.settings:
                    continue
                width = self.settings[name]["width"]
                self.deadlines[name] = 0
                rp = rep.create.render_product(path, (width, width * 3 // 4))
                try:
                    if width * 3 // 4 < 300:
                        # Same DLSS input floor as Isaac Sim 6.2 CameraSensor.
                        prim = omni.usd.get_context().get_stage().GetPrimAtPath(rp.path)
                        prim.ApplyAPI("OmniRtxPostDebugSettingsAPI_1")
                        prim.GetAttribute("omni:rtx:post:aa:op").Set("none")
                    ann = rep.AnnotatorRegistry.get_annotator("rgb", device="cuda", do_array_copy=False)
                    ann.attach([rp.path])
                except Exception:
                    rp.destroy()
                    raise
                self.products[name] = (rp, ann)
            if any(opt["record"] for opt in self.settings.values()):
                import h5py

                self.output.mkdir(parents=True, exist_ok=True)
                self.record = h5py.File(self.output / f"reviews_{time.time_ns()}.h5", "x")
        except Exception as exc:
            self.close()
            self.warning = str(exc)

    def begin(self):
        now = time.monotonic()
        self.due = [name for name, t in self.deadlines.items() if t <= now]
        for name in self.due:
            # Late Kit wakeups should not permanently shift the camera clock.
            # Skip missed captures instead of queuing a burst after a pause.
            period = 1 / self.settings[name]["hz"]
            scheduled = self.deadlines[name] or now
            self.deadlines[name] = scheduled + (int((now - scheduled) / period) + 1) * period
        self.next = min(self.deadlines.values(), default=0)
        return bool(self.due)

    def rates(self, now):
        rates = {}
        for name, settings in self.settings.items():
            samples = self.captures.get(name)
            if not samples or now - samples[-1] > max(1., 2 / settings["hz"]):
                rates[name] = 0.
            elif len(samples) > 1:
                rates[name] = round((len(samples) - 1) / (samples[-1] - samples[0]), 1)
        return rates

    def finish(self, stamp):
        for name in self.due:
            # Enabling/disabling Hydra per sample rebuilds the render graph.
            # Keep only selected products live and throttle readback, encoding and recording.
            _, ann = self.products[name]
            data = ann.get_data()
            arr = data.numpy() if hasattr(data, "numpy") else np.asarray(data)
            if arr.ndim != 3 or arr.shape[2] < 3 or not arr.size:
                continue
            rgb = np.ascontiguousarray(arr[:, :, :3])
            self.frames.put(name, rgb)
            self.captures.setdefault(name, deque(maxlen=30)).append(stamp)
            if self.record is not None and self.settings[name]["record"]:
                for k, v in (("rgb", rgb), ("time", np.float64(stamp))):
                    key = f"{name}/{k}"
                    if key not in self.record:
                        self.record.create_dataset(
                            key,
                            shape=(0, *v.shape),
                            maxshape=(None, *v.shape),
                            dtype=v.dtype,
                            chunks=(1, *v.shape),
                            compression="lzf",
                        )
                    ds = self.record[key]
                    ds.resize(len(ds) + 1, axis=0)
                    ds[-1] = v


if __name__ == "__main__":
    encode()
