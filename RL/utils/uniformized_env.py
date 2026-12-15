"""Fixed-interval uniformization of exponential QGym networks (arXiv:2008.01644, §2).

Queue and server indices are zero-based. An action selects one queue per
server (-1 for idle). States and actions are explicit so two paths can share
the same event without sharing mutable simulator state.
"""
from bisect import bisect_right
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np


class Event(NamedTuple):
    kind: str
    queue: int
    server: Optional[int]
    rate: float
    delta: tuple


class UniformizedEnv:
    def __init__(self, config):
        if config["lam_type"] != "constant" or config.get("service_type") not in (
                None, "exp", "exponential"):
            raise ValueError("Only constant Poisson arrivals and exponential service are supported")
        name = config.get("env_type", config["name"])
        data = Path(__file__).resolve().parents[2] / "configs" / "env_data" / name

        def array(value, suffix):
            if value is None:
                value = np.load(data / f"{name}_{suffix}.npy")
            return np.asarray(value, dtype=float)

        pool = config.get("num_pool", 1)
        self.network = array(config["network"], "network").repeat(pool, axis=0)
        self.mu = array(config["mu"], "mu").repeat(pool, axis=0)
        self.s, self.q = self.network.shape
        self.h = tuple(map(float, config["h"]))
        lam = array(config["lam_params"]["val"], "lam").reshape(-1)
        if (self.mu.shape != self.network.shape or len(self.h) != self.q
                or len(lam) != self.q or not np.isin(self.network, [0, 1]).all()
                or not np.isfinite(lam).all() or (lam < 0).any()
                or not np.isfinite(self.mu).all() or (self.mu < 0).any()):
            raise ValueError("Invalid network dimensions, compatibility mask or rates")
        raw = config.get("queue_event_options")
        if raw is None:
            self.delta = np.vstack((np.eye(self.q), -np.eye(self.q)))
        else:
            self.delta = array(None if isinstance(raw, str) and raw == "custom" else raw, "delta")
        if (self.delta.shape != (2 * self.q, self.q)
                or not np.isin(self.delta, [-1, 0, 1]).all()):
            raise ValueError("Expected one arrival and one completion row per queue")
        self.delta = self.delta.astype(int).tolist()
        self.arrivals = lam.tolist()
        self.events = []
        # A zero arrival row disables even a nonzero placeholder rate.
        for j, rate in enumerate(self.arrivals):
            if rate and any(self.delta[j]):
                self.events.append(Event("arrival", j, None, rate, tuple(self.delta[j])))
        # Queue-major order keeps the criss-cross completion slots Q1, Q2, Q3.
        self.priority = []
        for j in range(self.q):
            servers = [i for i in range(self.s) if self.network[i, j] and self.mu[i, j] > 0]
            self.priority.append(sorted(servers, key=lambda i: -self.mu[i, j]))
            for i in servers:
                self.events.append(Event("completion", j, i, float(self.mu[i, j]),
                                         tuple(self.delta[self.q + j])))
        if not self.events:
            raise ValueError("No positive-rate events")
        cumulative = np.cumsum([event.rate for event in self.events])
        self.B = float(cumulative[-1])
        self.bounds = (cumulative / self.B).tolist()

    def candidate(self, u):
        """Choose the fixed interval [lower, upper), before testing availability."""
        if not 0 <= u < 1:
            raise ValueError("Expected 0 <= u < 1")
        return self.events[bisect_right(self.bounds, u)]

    def assigned(self, state, action, j):
        """QGym assigns the fastest selected servers to available jobs first."""
        return [i for i in self.priority[j] if action[i] == j][:state[j]]

    def step(self, state, action, event):
        """Return (next queue tuple, pre-transition holding cost, accepted)."""
        cost = sum(w * n for w, n in zip(self.h, state))
        if event.server is not None and event.server not in self.assigned(state, action, event.queue):
            return tuple(state), cost, False
        after = tuple(n + change for n, change in zip(state, event.delta))
        if min(after) < 0:
            raise ValueError("Routing would produce a negative queue")
        return after, cost, True
