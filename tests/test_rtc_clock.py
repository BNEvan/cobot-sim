"""RTC chunk handoff follows simulated ticks at different inference speeds."""
from concurrent.futures import Future
from contextlib import closing
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from cobot_sim.rtc import SimTickRtc


class RtcClock(TestCase):
    def setUp(self):
        self.bootstrap = np.repeat(np.arange(50, dtype=np.float32)[:, None], 14, axis=1)
        self.next_chunk = self.bootstrap + 100
        self.client = Mock()
        self.client.infer.return_value = self.bootstrap, {}

    def test_handoff_discards_only_elapsed_sim_ticks(self):
        for elapsed in (1, 7, 25):
            with self.subTest(elapsed=elapsed), closing(SimTickRtc(self.client)) as rtc:
                pending = Future()
                rtc.worker.submit = Mock(return_value=pending)
                for tick in range(25 + elapsed):
                    self.assertEqual(rtc.next({}, tick)[0], tick)
                pending.set_result((self.next_chunk, {"roundtrip_ms": 1000.}))
                self.assertEqual(rtc.next({}, 25 + elapsed)[0], 100 + elapsed)
                self.assertEqual(rtc.log[-1]["elapsed_sim_ticks"], elapsed)
                self.assertEqual(rtc.worker.submit.call_args.kwargs["horizon"], 25)

    def test_timeout_reaches_rollout_when_queue_drains(self):
        with closing(SimTickRtc(self.client)) as rtc:
            pending = Future()
            rtc.worker.submit = Mock(return_value=pending)
            for tick in range(50):
                self.assertEqual(rtc.next({}, tick)[0], tick)
            pending.set_exception(TimeoutError("policy timed out"))
            with self.assertRaisesRegex(TimeoutError, "policy timed out"):
                rtc.next({}, 50)
