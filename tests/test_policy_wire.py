"""Transport contract test with a loopback fixture. It does not load a model."""
import os
import threading
import unittest

import numpy as np

from cobot_sim.policy import CAMERAS, Policy, observation


@unittest.skipUnless(os.getenv("COBOT_TEST_LOOPBACK") == "1", "requires a loopback socket")
class OpenPiWire(unittest.TestCase):
    def test_sync_and_guided_envelopes(self):
        from openpi_client import msgpack_numpy
        from execution_methods.rtc.protocol import RTCRequest
        from websockets.sync.server import serve

        received = []

        def handler(connection):
            connection.send(msgpack_numpy.packb({"rtc_protocol_version": 1}))
            for message in connection:
                req = RTCRequest.from_mapping(msgpack_numpy.unpackb(message))
                received.append(req)
                connection.send(msgpack_numpy.packb({
                    "protocol_version": 1, "session_id": req.session_id, "request_id": req.request_id,
                    "actions_robot": np.zeros((50, 14), np.float32), "action_horizon": 50,
                    "model_infer_ms": 1., "rtc_enabled": True,
                }))

        with serve(handler, "127.0.0.1", 0, compression=None, max_size=None) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                client = Policy(f"ws://127.0.0.1:{server.socket.getsockname()[1]}", timeout=2)
                try:
                    frames = {key: np.zeros((480, 640, 3), dtype=np.uint8) for key in CAMERAS}
                    obs = observation(np.zeros(14), frames, "test")
                    actions, _ = client.infer(obs)
                    _, _ = client.infer(obs, previous=actions[25:], delay=3)
                finally:
                    client.close()
            finally:
                server.shutdown()
                thread.join()

        self.assertEqual(received[0].previous_actions_robot.shape, (0, 14))
        self.assertEqual(received[1].previous_actions_robot.shape, (25, 14))
        self.assertEqual(received[1].inference_delay_steps, 3)
        self.assertEqual(received[0].observation["images"]["cam_high"].shape, (3, 480, 640))
