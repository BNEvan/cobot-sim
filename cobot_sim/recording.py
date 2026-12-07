"""HDF5 episode records and raw-state replay for the Cobot rollout tools."""
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from .cameras import REVIEW_CAMERAS
from .policy import CAMERAS

CAMERA_SUFFIX = dict(zip(CAMERAS, ("high", "left", "right"), strict=True))


class Episode:
    """Append frames incrementally, publishing a single file on successful close."""

    def __init__(self, path, fps, metadata, *, background=False):
        self.path = Path(path)
        self.fps = fps
        self.metadata = metadata
        self.count = 0
        self.fields = {}
        self.background = background
        self.pending = deque()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, prefix=f".{self.path.name}.", delete=False) as temporary:
            self.temp = Path(temporary.name)
        self.file = h5py.File(self.temp, "w")
        self.file.attrs["sim"] = True
        self.file.attrs["fps"] = self.fps
        self.file.attrs["metadata_json"] = json.dumps(self.metadata)
        if self.background:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hdf5")
        return self

    def append(self, tick, state, requested, applied, frames, diagnostics=None):
        row = {"rollout/sample_timestamp": np.float64(tick / self.fps),
               "observations/qpos": np.asarray(state, dtype=np.float32),
               "rollout/requested_action": np.asarray(requested, dtype=np.float32),
               "action": np.asarray(applied, dtype=np.float32),
               "rollout/valid_mask/qpos": np.bool_(True), "rollout/valid_mask/action": np.bool_(True)}
        for name in CAMERAS:
            row[f"observations/images/{name}"] = frames[name]
            row[f"rollout/valid_mask/camera_{CAMERA_SUFFIX[name]}"] = np.bool_(True)
        for name in REVIEW_CAMERAS:
            if name in frames:
                row[f"rollout/preview_images/{name}"] = frames[name]
        for key, value in (diagnostics or {}).items():
            row[f"rollout/{key}"] = value
        if self.background:
            # RGB is already a private snapshot from read_rgb. The caller
            # transfers ownership here. Bound the queue and never skip frames.
            while self.pending and (len(self.pending) >= 4 or self.pending[0].done()):
                self.pending[0].result()
                self.pending.popleft()
            self.pending.append(self.pool.submit(self._write, self.count, row))
        else:
            self._write(self.count, row)
        self.count += 1

    def _write(self, index, row):
        for name, value in row.items():
            value = np.asarray(value)
            if name not in self.fields:
                compression = "lzf" if value.ndim == 3 and value.dtype == np.uint8 else None
                self.fields[name] = self.file.create_dataset(name, shape=(0, *value.shape), maxshape=(None, *value.shape),
                                         dtype=value.dtype, chunks=(1, *value.shape), compression=compression)
            field = self.fields[name]
            field.resize(index + 1, axis=0)
            field[index] = value

    def __exit__(self, exc_type, *_):
        try:
            try:
                if self.background:
                    self.pool.shutdown(wait=True)
                    for future in self.pending:
                        future.result()
                if exc_type is None:
                    self.file.attrs["metadata_json"] = json.dumps(self.metadata)
            finally:
                self.file.close()
            if exc_type is None and self.count:
                os.replace(self.temp, self.path)
        finally:
            self.temp.unlink(missing_ok=True)


def replay_frames(path):
    with h5py.File(path, "r") as recording:
        timestamp = np.asarray(recording["rollout/sample_timestamp"])
        action = np.asarray(recording["action"], dtype=np.float32)
        state = np.asarray(recording["observations/qpos"][0], dtype=np.float32)
        valid = recording["rollout/valid_mask/action"][:]
    if (action.ndim != 2 or action.shape[1] != 14 or len(action) != len(timestamp)
            or not len(timestamp) or not np.isfinite(timestamp).all()
            or not np.isfinite(action[valid]).all() or np.any(np.diff(timestamp) <= 0)):
        raise ValueError("Invalid action sequence or non-monotonic replay time")
    return state, timestamp - timestamp[0], action, valid
