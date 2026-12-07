"""Prepare pinned upstream assets and migration files without altering archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen
import xml.etree.ElementTree as ET

from .assets import PIN, SOURCE

GITHUB = f"https://raw.githubusercontent.com/agilexrobotics/mobile_aloha_sim/{PIN}/"


def fetch_file(root, name):
    target = root / name
    if target.is_file() and target.stat().st_size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        part = Path(staging) / "asset"
        with urlopen(GITHUB + quote(name), timeout=120) as response, part.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        part.replace(target)
    return target


def fetch_upstream(root):
    urdf = fetch_file(root, SOURCE)
    meshes = sorted({mesh.attrib["filename"].removeprefix("package://")
                    for mesh in ET.parse(urdf).findall(".//mesh")})
    with ThreadPoolExecutor(max_workers=6) as pool:
        for name, _ in zip(meshes, pool.map(lambda name: fetch_file(root, name), meshes), strict=True):
            print(name, flush=True)
    print(f"AgileX {PIN}: {len(meshes)} unique meshes", flush=True)


def unpack_migration(source, root, include_checkpoint):
    root.mkdir(parents=True, exist_ok=True)
    archives = ["task2-sources.tar.gz", "task2-supplement.tar.gz"]
    if include_checkpoint:
        archives.append("checkpoint-step_2000.tar")
    for name in archives:
        marker = root / (name + ".extracted")
        if marker.is_file():
            continue
        with tarfile.open(source / name) as archive:
            archive.extractall(root, filter="data")
        marker.touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("upstream", "migration"))
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--source", type=Path, default=Path("real2sim_trans"))
    parser.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    if args.mode == "upstream":
        fetch_upstream(args.build / "upstream")
    else:
        unpack_migration(args.source, args.build / "migration", args.checkpoint)
