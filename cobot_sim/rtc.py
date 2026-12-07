"""Asynchronous RTC queue indexed by simulator ticks, not wall time."""
from concurrent.futures import ThreadPoolExecutor


class SimTickRtc:
    def __init__(self, policy, min_execution_horizon=25, initial_delay=4):
        if min(min_execution_horizon, initial_delay) < 1:
            raise ValueError("RTC horizon and initial delay must be positive")
        self.policy = policy
        self.minimum = min_execution_horizon
        self.delay = initial_delay
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.log = []
        self.chunk = None
        self.cursor = 0
        self.started = None
        self.pending = None
        self.horizon = None

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)

    def _initialize(self, obs, tick):
        self.chunk, timing = self.policy.infer(obs, horizon=self.minimum)
        self.horizon = len(self.chunk)
        self.log.append({"tick": tick, "mode": "bootstrap", **timing})
        if self.horizon <= self.minimum:
            raise ValueError("Action chunk is too short for the configured RTC execution horizon")

    def _complete(self, tick, wait=False):
        if self.pending is None or not (wait or self.pending.done()):
            return
        actions, timing = self.pending.result()
        used = tick - self.started
        if used >= len(actions):
            raise RuntimeError("RTC response arrived after its entire action chunk elapsed")
        self.chunk = actions
        self.cursor = used
        self.pending = None
        self.delay = max(1, used + 1)
        self.log.append({"tick": tick, "mode": "guided", "elapsed_sim_ticks": used, **timing})

    def next(self, obs, tick):
        if self.chunk is None:
            self._initialize(obs, tick)
        self._complete(tick)
        if self.pending is None and self.cursor >= self.minimum and self.cursor < len(self.chunk):
            self.started = tick
            self.pending = self.worker.submit(
                self.policy.infer, obs, previous=self.chunk[self.cursor:].copy(),
                delay=min(self.delay, len(self.chunk) - self.cursor - 1), horizon=self.cursor,
            )
        # Pause ticks while out of actions. The transport raises a bounded timeout.
        if self.cursor >= len(self.chunk):
            self._complete(tick, wait=True)
            if self.cursor >= len(self.chunk):
                raise RuntimeError("RTC action queue exhausted")
        action = self.chunk[self.cursor]
        self.cursor += 1
        return action
