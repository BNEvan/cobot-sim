"""Child entry point in the separate OpenPI interpreter."""

import argparse
from pathlib import Path

from openpi.policies.policy_config import create_trained_policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.shared.normalize import deserialize_json
from openpi.training.config import get_config
from rtc_openpi.policy import RTCPolicy


def main():
    parser = argparse.ArgumentParser()
    for name in ("host", "config", "checkpoint", "stats", "prompt"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    policy = RTCPolicy(
        create_trained_policy(
            get_config(args.config),
            args.checkpoint,
            default_prompt=args.prompt,
            norm_stats=deserialize_json(Path(args.stats).read_text()),
        )
    )
    WebsocketPolicyServer(
        policy=policy, host=args.host, port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
