"""Export aligned HDF5 episodes with the migrated LeRobot/ OpenPI loader."""
import argparse
from dataclasses import replace
from itertools import chain
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .launch import default_model, openpi_config, registry
from .policy import CAMERAS, episode_prompt


def dataset_description(paths, specified_fps):
    fps = specified_fps
    shape = None
    for path in paths:
        with h5py.File(path) as f:
            timestamps = f["rollout/sample_timestamp"][:]
            if len(timestamps) < 2:
                raise ValueError(f"{path}: at least two frames are required")
            dt = np.diff(timestamps)
            if fps is None:
                fps = int(f.attrs["fps"]) if "fps" in f.attrs else int(round(1 / np.median(dt)))
            if fps <= 0 or not np.allclose(dt, 1 / fps, atol=.002, rtol=0):
                raise ValueError(f"{path}: irregular or inconsistent FPS; resample before merging")
            for key in ("action", "qpos", "camera_high", "camera_left", "camera_right"):
                valid = f[f"rollout/valid_mask/{key}"][:]
                if valid.shape != timestamps.shape or not valid.all():
                    raise ValueError(f"{path}: invalid {key} samples must be repaired before export")
            for key in ("observations/qpos", "action"):
                if f[key].shape != (len(timestamps), 14) or not np.isfinite(f[key][:]).all():
                    raise ValueError(f"{path}: expected finite 14-dimensional {key}")
            for name in CAMERAS:
                image = f[f"observations/images/{name}"]
                if shape is None:
                    shape = image.shape[1:]
                if image.shape != (len(timestamps), *shape) or len(shape) != 3 or shape[-1] != 3 or image.dtype != np.uint8:
                    raise ValueError(f"{path}: inconsistent HWC RGB uint8 data")
    return fps, shape


def run(args, *, additional_inputs=()):
    cache_root = args.root.resolve()
    os.environ["HF_LEROBOT_HOME"] = str(cache_root)
    os.environ.setdefault("HF_HOME", str(cache_root / ".hf"))
    tokenizer_cache = Path("build/migration/runtime/openpi_data").resolve()
    if (tokenizer_cache / "big_vision/paligemma_tokenizer.model").is_file():
        os.environ.setdefault("OPENPI_DATA_HOME", str(tokenizer_cache))
    output = cache_root / args.repo_id
    model = registry()[args.model]
    if args.check_existing:
        shape = check_openpi_loader(args.repo_id, model["config"])
        print(json.dumps({"dataset": str(output), "model": args.model, "openpi_loader_checked": True,
                          "openpi_action_batch_shape": shape}))
        return
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    fps, shape = dataset_description(args.inputs, args.fps)
    vector = {"dtype": "float32", "shape": (14,), "names": None}
    features = {"observation.state": vector, "action": vector}
    for name in CAMERAS:
        features[f"observation.images.{name}"] = {"dtype": "image", "shape": shape,
                                                  "names": ["height", "width", "channels"]}
    if output.exists():
        raise FileExistsError(f"Dataset already exists: {output}")
    cache_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_root) as staging:
        destination = Path(staging) / "dataset"
        dataset = LeRobotDataset.create(repo_id=args.repo_id, fps=fps, root=destination,
                                         robot_type="cobot_piper", features=features, use_videos=False,
                                         image_writer_threads=4)
        try:
            def validated_inputs():
                for path in additional_inputs:
                    if dataset_description([path], fps) != (fps, shape):
                        raise ValueError(f"{path}: inconsistent image dimensions")
                    yield path

            for path in chain(args.inputs, validated_inputs()):
                with h5py.File(path) as f:
                    prompt = episode_prompt(f, model["prompt"])
                    images = {f"observation.images.{n}": f[f"observations/images/{n}"] for n in CAMERAS}
                    states, actions = f["observations/qpos"][:], f["action"][:]
                    for i, (state, action) in enumerate(zip(states, actions, strict=True)):
                        fields = {key: stream[i] for key, stream in images.items()}
                        dataset.add_frame({"observation.state": state, "action": action, "task": prompt, **fields})
                        # LeRobot's image queue is unbounded. Limit in-flight RGB
                        # data to 24 frames, even for multi-minute recordings.
                        if (i + 1) % 24 == 0:
                            dataset.image_writer.wait_until_done()
                        if (i + 1) % 120 == 0 or i + 1 == len(actions):
                            print(f"{path.name}: {i + 1}/{len(actions)}", flush=True)
                    dataset.save_episode()
                    # LeRobot 2.1 retains the embedded PNGs in an in-memory
                    # dataset even after writing each episode to parquet.
                    dataset.hf_dataset = dataset.create_hf_dataset()
        finally:
            dataset.stop_image_writer()
        output.parent.mkdir(parents=True, exist_ok=True)
        destination.rename(output)

    summary = {"dataset": str(output), "model": args.model, "fps": fps, "openpi_loader_checked": not args.export_only}
    if not args.export_only:
        summary["openpi_action_batch_shape"] = check_openpi_loader(args.repo_id, model["config"])
    print(json.dumps(summary))


def openpi_probe_config(repo_id, config_name):
    from openpi.training import config

    original = openpi_config(config_name)
    factory = original.data
    base = replace(factory.base_config or config.DataConfig(), prompt_from_task=True)
    repack, *remaining = factory.repack_transforms.inputs
    repack = replace(repack, structure={**repack.structure, "prompt": "prompt"})
    data = replace(factory, repo_id=repo_id, base_config=base,
                   repack_transforms=replace(factory.repack_transforms, inputs=[repack, *remaining]))
    return replace(original, data=data, batch_size=1, num_workers=0)


def check_openpi_loader(repo_id, config_name):
    from openpi.training import data_loader

    probe_cfg = openpi_probe_config(repo_id, config_name)
    loader = data_loader.create_data_loader(probe_cfg, skip_norm_stats=True, shuffle=False, num_batches=1)
    _, actions = next(iter(loader))
    expected = (1, probe_cfg.model.action_horizon, probe_cfg.model.action_dim)
    if tuple(actions.shape) != expected:
        raise ValueError(f"OpenPI action batch has shape {actions.shape}, expected {expected}")
    if not np.isfinite(np.asarray(actions)).all():
        raise ValueError("OpenPI loader emitted non-finite action data")
    return list(actions.shape)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", nargs="*", type=Path)
    cli.add_argument("--root", type=Path, default=Path("build/datasets"))
    cli.add_argument("--repo-id", default="local/cobot_cube")
    cli.add_argument("--fps", type=int)
    cli.add_argument("--model", choices=registry(), default=default_model())
    cli.add_argument("--export-only", action="store_true", help="Write LeRobot data without loading OpenPI")
    cli.add_argument("--check-existing", action="store_true", help="Read one OpenPI batch from an existing export")
    args = cli.parse_args()
    if args.check_existing and (args.inputs or args.export_only):
        cli.error("--check-existing reads --repo-id without HDF5 inputs or --export-only")
    if not args.check_existing and not args.inputs:
        cli.error("Supply HDF5 inputs or --check-existing")
    run(args)
