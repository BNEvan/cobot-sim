"""Export one MP4 per stored RGB stream using the episode's recorded frame rate."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py

from .cameras import REVIEW_CAMERAS
from .policy import CAMERAS


def export_video(episode, output):
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(episode) as f, TemporaryDirectory(dir=output) as temp:
        streams = {name: f"observations/images/{name}" for name in CAMERAS}
        for name in REVIEW_CAMERAS:
            dataset = f"rollout/preview_images/{name}"
            if dataset in f:
                streams[name] = dataset
        for name, dataset in streams.items():
            frames = f[dataset]
            _, height, width, _ = frames.shape
            path = Path(temp) / f"{name}.mp4"
            args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                    "-video_size", f"{width}x{height}", "-framerate", str(int(f.attrs["fps"])),
                    "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
            with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
                try:
                    for frame in frames:
                        encoder.stdin.write(frame.tobytes())
                finally:
                    encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError(f"Video encoding failed for {name}")
            path.replace(output / path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export_video(args.episode, args.output)
