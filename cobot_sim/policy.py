"""Bounded OpenPI RTC v1 client used by the simulator and offline probes."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

from .workbench import DUCK_LAYOUT, POTATO_LAYOUT

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
CUBE_PROMPT = "Pick up the cube on the left and put it in the target area on the right."
CUBE_TASK = "cube_placement"


def scene_prompt(layout):
    if layout == DUCK_LAYOUT:
        return "Pick up the yellow rubber duck on the left and put it into the blue cup on the right."
    if layout == POTATO_LAYOUT:
        return "Pick up the potato on the left and put it in the plate on the right."
    return CUBE_PROMPT


def policy_context(model_id, prompt=None, *, layout=None):
    """Score the selected scene independently of the connected policy."""
    from .launch import registry
    model = registry().get(model_id, {})
    task = model.get("task")
    instruction = (prompt or "").strip() or scene_prompt(layout)
    scene_task, metric = {
        DUCK_LAYOUT: ("duck_placement", "duck_in_cup"),
        POTATO_LAYOUT: ("potato_placement", "potato_in_plate"),
    }.get(layout, (CUBE_TASK, "cube_placed_on_target"))
    scope = "unknown_model_task" if not task else (
        "same_task" if task == scene_task else "cross_task"
    )
    return dict(scene_task=scene_task, model_task=task, evaluation_scope=scope,
                success_metric=metric, prompt=instruction)


def observation(state, images, prompt):
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected 14 finite robot state values")
    result = {}
    for name in CAMERAS:
        image = np.asarray(images[name])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f"{name} must contain HWC RGB uint8")
        result[name] = np.ascontiguousarray(image.transpose(2, 0, 1))
    return {"state": state, "images": result, "prompt": prompt}


def episode_prompt(sample, fallback):
    metadata = json.loads(sample.attrs.get("metadata_json", "{}"))
    return metadata.get("prompt") or fallback


def sample_frame(path, index=0, *, prompt=None, model=None):
    from .launch import default_model, registry
    import h5py
    with h5py.File(path, "r") as sample:
        names = ("qpos", "camera_high", "camera_left", "camera_right")
        if not all(sample[f"rollout/valid_mask/{name}"][index] for name in names):
            raise ValueError(f"Frame {index} includes invalid robot state or camera data")
        task = prompt or episode_prompt(sample, registry()[model or default_model()]["prompt"])
        return observation(sample["observations/qpos"][index],
                           {name: sample[f"observations/images/{name}"][index] for name in CAMERAS}, task)


class Policy:
    def __init__(self, endpoint, timeout=60):
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect
        url = urlsplit(endpoint)
        if url.scheme not in {"ws", "wss"} or not url.hostname or url.username or url.password:
            raise ValueError("Use a WebSocket URL without embedded credentials")
        self.timeout = timeout
        self.codec = msgpack_numpy
        self.connection = connect(endpoint, open_timeout=timeout, close_timeout=2,
                                  compression=None, max_size=32 * 1024 * 1024)
        try:
            self.metadata = self._receive()
            if self.metadata.get("rtc_protocol_version") != 1:
                raise ValueError("Server must advertise OpenPI RTC protocol v1")
        except BaseException:
            self.close()
            raise
        self.session = uuid4().hex
        self.request_id = 0

    def close(self):
        self.connection.close()

    def _receive(self):
        from websockets.exceptions import ConnectionClosed

        try:
            message = self.connection.recv(timeout=self.timeout)
        except ConnectionClosed as exc:
            raise RuntimeError(f"OpenPI closed the WebSocket: {exc}") from exc
        if not isinstance(message, bytes):
            raise RuntimeError(f"OpenPI returned a text error: {message[:1000]}")
        payload = self.codec.unpackb(message)
        if not isinstance(payload, dict):
            raise ValueError("Invalid OpenPI payload")
        return payload

    def infer(self, obs, previous=None, delay=0, horizon=25):
        from execution_methods.rtc.protocol import RTCRequest, RTCResponse
        from websockets.exceptions import ConnectionClosed

        self.request_id += 1
        old = np.empty((0, 14), dtype=np.float32) if previous is None else previous
        request = RTCRequest(1, self.session, self.request_id, obs, old, delay, horizon)
        start = time.monotonic()
        try:
            self.connection.send(self.codec.packb(request.to_mapping()))
        except ConnectionClosed as exc:
            raise RuntimeError(f"OpenPI closed the WebSocket: {exc}") from exc
        result = self._receive()
        validated = RTCResponse.from_mapping({key: value for key, value in result.items() if key in RTCResponse._FIELDS})
        if (validated.session_id, validated.request_id) != (self.session, self.request_id):
            raise ValueError("Response does not match the active policy request")
        actions = validated.actions_robot
        if actions.shape != (validated.action_horizon, 14) or not len(actions):
            raise ValueError(f"Unexpected action chunk shape: {actions.shape}")
        return actions, {"roundtrip_ms": (time.monotonic() - start) * 1000,
                         "model_ms": validated.model_infer_ms}


def probe(args):
    source = sample_frame(args.sample, prompt=args.prompt, model=args.model)
    with closing(Policy(args.endpoint, args.timeout)) as client:
        actions, sync = client.infer(source)
        report = {"endpoint": args.endpoint, "sample": str(args.sample), "prompt": source["prompt"],
                  "model_profile": args.model, "evaluation_scope": "offline_sample",
                  "action_shape": list(actions.shape), "sync": sync}
        if not args.sync_only:
            _, report["rtc_nonempty_history"] = client.infer(source, previous=actions, delay=1)
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    from .launch import default_model, registry
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=registry(), default=default_model())
    cli.add_argument("--prompt")
    cli.add_argument("--sample", type=Path, required=True)
    cli.add_argument("--endpoint", default="ws://127.0.0.1:8000")
    cli.add_argument("--timeout", type=float, default=120)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--sync-only", action="store_true")
    probe(cli.parse_args())
