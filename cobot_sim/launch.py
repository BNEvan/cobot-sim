"""Launch OpenPI in its own Python environment and preserve the RTC overlay."""

import argparse
import json
import os
import subprocess
from pathlib import Path

REGISTRY = Path(__file__).with_name("models.json")


def registry():
    return json.loads(REGISTRY.read_text())


def default_model():
    return next(iter(registry()), "")


def openpi_config(name):
    from openpi.training import config

    if name != "pi05_duck_cup":
        return config.get_config(name)

    from openpi import transforms
    from openpi.models.pi0_config import Pi0Config
    from .policy import CAMERAS

    fields = {
        "images": {cam: f"observation.images.{cam}" for cam in CAMERAS},
        "state": "observation.state",
        "actions": "action",
        "prompt": "prompt",
    }
    return config.TrainConfig(
        name=name,
        model=Pi0Config(pi05=True),
        data=config.LeRobotAlohaDataConfig(
            repo_id="local/duck_cup_pi05",
            assets=config.AssetsConfig(asset_id="duck_cup_pi05"),
            base_config=config.DataConfig(prompt_from_task=True),
            # The demonstrations use Cobot joint radians and gripper gaps in metres.
            adapt_to_pi=False,
            use_delta_joint_actions=True,
            repack_transforms=transforms.Group(inputs=[transforms.RepackTransform(fields)]),
        ),
    )


def serve(args):
    bundle = args.migration.resolve()
    openpi = bundle / "runtime/openpi"
    rtc = bundle / "deployment/pi05/common"
    model = registry()[args.model]
    checkpoint = bundle / model["checkpoint"]
    stats = checkpoint / model["stats"]
    entry = Path(__file__).with_name("openpi_server.py").resolve()
    for path in (entry, checkpoint / "params/manifest.ocdbt", stats):
        if not path.is_file():
            raise SystemExit(f"Missing {path}; run prepare migration --checkpoint")
    env = os.environ.copy()
    env.update(
        OPENPI_DATA_HOME=str(bundle / "runtime/openpi_data"),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        PYTHONPATH=os.pathsep.join(
            map(
                str,
                (
                    Path(__file__).resolve().parent.parent,
                    rtc / "rtc_overlay",
                    rtc / "runtime_lib",
                    openpi / "src",
                    openpi / "packages/openpi-client/src",
                ),
            )
        ),
    )
    env.setdefault("JAX_COMPILATION_CACHE_DIR", str(bundle.parent / "jax-cache"))
    executable = str(args.python.absolute())
    backend = subprocess.run(
        [
            executable,
            "-c",
            "import jax; assert jax.devices('gpu'); "
            "print(jax.jit(lambda x: x+1)(jax.device_put(1, jax.devices('gpu')[0])).block_until_ready())",
        ],
        cwd=openpi,
        env=env,
        check=False,
    )
    if backend.returncode:
        return backend.returncode
    os.chdir(openpi)
    cmd = [
        executable,
        str(entry),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--prompt",
        args.prompt or model["prompt"],
        "--config",
        model["config"],
        "--checkpoint",
        str(checkpoint),
        "--stats",
        str(stats),
    ]
    os.execve(executable, cmd, env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python", type=Path, required=True, help="Interpreter in the isolated OpenPI environment"
    )
    parser.add_argument("--migration", type=Path, default=Path("build/migration"))
    parser.add_argument("--model", choices=registry(), default=default_model())
    parser.add_argument("--prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    options = parser.parse_args()
    if not options.model:
        parser.error("Register at least one model in models.json")
    raise SystemExit(serve(options))
