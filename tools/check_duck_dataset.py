"""Compare each exported duck episode to its source and load π0.5 action chunks."""
import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import pyarrow.compute as pc
import pyarrow.parquet as pq

from cobot_sim.duck_collect import FPS, PROMPT, publish
from cobot_sim.duck_scenes import SLOTS
from cobot_sim.export import dataset_description, openpi_probe_config
from cobot_sim.launch import default_model, registry
from cobot_sim.policy import CAMERAS


def compare(path, parquet, index, start):
    with h5py.File(path) as source:
        meta = json.loads(source.attrs["metadata_json"])
        scene = meta["scene"]
        if not meta["success"] or meta["prompt"] != PROMPT:
            raise ValueError(f"{path}: failed episode or incorrect instruction")
        if (scene["kind"], scene["arm"]) != SLOTS[index % len(SLOTS)]:
            raise ValueError(f"{path}: incorrect scene allocation")
        frames = len(source["action"])
        for key in ("duck_pose", "cup_pose", "tcp_m", "speeds"):
            values = source[f"rollout/{key}"][:]
            if len(values) != frames or not np.isfinite(values).all():
                raise ValueError(f"{path}: invalid {key}")
        table = pq.ParquetFile(parquet)
        if table.metadata.num_rows != frames:
            raise ValueError(f"{parquet}: inconsistent frame count")
        fields = ["index", "frame_index", "episode_index", "timestamp", "task_index", "action", "observation.state"]
        values = table.read(columns=fields).to_pydict()
        np.testing.assert_array_equal(values["index"], start + np.arange(frames))
        np.testing.assert_array_equal(values["frame_index"], np.arange(frames))
        np.testing.assert_array_equal(values["episode_index"], index)
        np.testing.assert_array_equal(values["task_index"], 0)
        np.testing.assert_allclose(values["timestamp"], source["rollout/sample_timestamp"][:], atol=2e-6)
        np.testing.assert_array_equal(values["action"], source["action"][:])
        np.testing.assert_array_equal(values["observation.state"], source["observations/qpos"][:])
        # Stream the encoded images in bounded batches. Decode a sample from
        # each end and the midpoint of every camera in every episode.
        count = 0
        columns = [f"observation.images.{name}" for name in CAMERAS]
        for batch in table.iter_batches(batch_size=16, columns=columns):
            for camera, field in zip(CAMERAS, columns, strict=True):
                column = batch.column(field).field("bytes")
                if column.null_count or np.min(pc.binary_length(column).to_numpy()) <= 0:
                    raise ValueError(f"{parquet}: empty camera samples")
                for frame in (0, frames // 2, frames - 1):
                    if count <= frame < count + len(batch):
                        raw = column[frame-count].as_py()
                        rgb = np.asarray(Image.open(io.BytesIO(raw)))
                        np.testing.assert_array_equal(rgb, source[f"observations/images/{camera}"][frame])
            count += len(batch)
        if count != frames:
            raise ValueError(f"{parquet}: incomplete RGB streams")
    return meta


def probe(repo_id, offsets):
    from openpi.training import data_loader

    cfg = openpi_probe_config(repo_id, registry()[default_model()]["config"])
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw = data_loader.create_torch_dataset(data, cfg.model.action_horizon, cfg.model)
    transformed = data_loader.transform_dataset(raw, data, skip_norm_stats=True)
    batches = data_loader.TorchDataLoader(transformed, local_batch_size=1, sampler=list(offsets.values()),
                                          num_batches=len(offsets), num_workers=0)
    loader = data_loader.DataLoaderImpl(data, batches)
    shapes = {}
    for label, (observation, actions) in zip(offsets, loader, strict=True):
        if tuple(actions.shape) != (1, 50, 32) or not np.isfinite(np.asarray(actions)).all():
            raise ValueError(f"{label}: invalid π0.5 action chunk")
        if not np.isfinite(np.asarray(observation.state)).all():
            raise ValueError(f"{label}: invalid π0.5 state")
        shapes[label] = list(actions.shape)
    return shapes


def check(args):
    os.environ["HF_LEROBOT_HOME"] = str(args.root.resolve())
    os.environ.setdefault("HF_HOME", str((args.root / ".hf").resolve()))
    os.environ.setdefault("OPENPI_DATA_HOME", str(Path("build/migration/runtime/openpi_data").resolve()))
    dataset = args.root / args.repo_id
    info = json.loads((dataset / "meta/info.json").read_text())
    paths = sorted((args.source / "episodes").glob("episode_*.hdf5"))
    if len(paths) != args.count or info["total_episodes"] != args.count:
        raise ValueError("Episode count mismatch")
    if info["codebase_version"] != "v2.1" or info["fps"] != FPS or info["total_tasks"] != 1:
        raise ValueError("Unexpected dataset format")
    if json.loads((dataset / "meta/tasks.jsonl").read_text())["task"] != PROMPT:
        raise ValueError("Incorrect dataset prompt")
    if dataset_description(paths, FPS) != (FPS, (480, 640, 3)):
        raise ValueError("Unexpected camera shape or sampling frequency")
    for name in ("episodes", "episodes_stats"):
        lines = (dataset / f"meta/{name}.jsonl").read_text().splitlines()
        np.testing.assert_array_equal([json.loads(line)["episode_index"] for line in lines], np.arange(args.count))
    start = 0
    coverage = Counter()
    grips = Counter()
    offsets = {}
    positions = []
    for i, path in enumerate(paths):
        relative = info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
        meta = compare(path, dataset / relative, i, start)
        scene = meta["scene"]
        positions.append((*scene["duck"], *scene["cup"]))
        label = scene["kind"] + ("_left" if scene["arm"] == 0 else "_right")
        coverage[label] += 1
        grip = scene.get("grasp", "head_tail")
        grips[grip] += 1
        offsets.setdefault(f"{label}_{grip}", start + meta["frames"] // 3)
        start += meta["frames"]
        print(f"Checked {i + 1}/{len(paths)}", flush=True)
    if len(set(positions)) != len(paths) or start != info["total_frames"]:
        raise ValueError("Duplicate initial positions or inconsistent total frame count")
    shapes = probe(args.repo_id, offsets)
    result = dict(episodes=len(paths), frames=start, unique_scenes=len(set(positions)), coverage=coverage, grasps=grips,
                  fps=FPS, rgb_samples_compared=len(paths)*9, openpi_action_shapes=shapes)
    publish(args.source / "validation.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/duck_cup_pi05"))
    parser.add_argument("--root", type=Path, default=Path("build/datasets"))
    parser.add_argument("--repo-id", default="local/duck_cup_pi05")
    parser.add_argument("--count", type=int, default=100)
    check(parser.parse_args())
