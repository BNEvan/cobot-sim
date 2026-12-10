"""Build the Cobot console's three-camera videos from successful duck episodes."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import h5py
import numpy as np

from cobot_sim.policy import CAMERAS


def preview(source, output, *, high_frames=None):
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(source) as f, TemporaryDirectory(dir=output) as temp:
        meta = json.loads(f.attrs["metadata_json"])
        scene = meta["scene"]
        if not meta["success"] or meta["layout"] != "duck-cup":
            raise ValueError(f"Not a successful duck episode: {source}")
        number = int(source.stem.removeprefix("episode_"))
        side = "right" if scene["arm"] else "left"
        target = output / f'{number:02}_{scene["kind"]}_{side}.mp4'
        video = Path(temp) / ".encoding.mp4"
        high, left, right = (f[f"observations/images/{name}"] for name in CAMERAS)
        if high_frames is not None:
            if high_frames.shape != high.shape or high_frames.dtype != np.uint8:
                raise ValueError(f"Invalid high-camera replay for {source}")
            high = high_frames
        count, height, width, _ = high.shape
        if high.shape != left.shape or high.shape != right.shape or count != meta["frames"]:
            raise ValueError(f"Inconsistent camera streams: {source}")
        # Stack the three RGB images without resampling, then enlarge the high
        # camera on the left and preserve both wrist images at native resolution.
        layout = (f"split=2[a][b];[a]crop=iw:{height}:0:0,scale=iw*2:ih*2[h];"
                  f"[b]crop=iw:{2*height}:0:{height}[w];[h][w]hstack")
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{3*height}", "-r", str(meta["fps"]), "-i", "-", "-filter_complex_threads", "2",
               "-filter_complex", layout, "-an", "-c:v", "libx264", "-threads", "3", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin:
                for frames in zip(high, left, right, strict=True):
                    encoder.stdin.write(np.vstack(frames).tobytes())
            if encoder.wait():
                raise RuntimeError(f"Failed to encode {source}")
        video.replace(target)
        return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("runs/duck_cup_pi05"))
    cli.add_argument("--count", type=int, default=100)
    cli.add_argument("--start", type=int, default=0, help="First episode to encode, zero-based")
    cli.add_argument("--wait", action="store_true", help="Wait for each HDF5 file during collection")
    args = cli.parse_args()
    for index in range(args.start, args.count):
        path = args.source / "episodes" / f"episode_{index:06}.hdf5"
        while args.wait and not path.is_file():
            time.sleep(2)
        print(preview(path, args.source / "previews"), flush=True)
