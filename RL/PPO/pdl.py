"""Time-weighted, queue-coupled comparison of two trusted ZO checkpoints."""
import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from RL.utils.rl_env import load_rl_p_env


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


class Actor:
    """Evaluate checkpoint tensors directly, without constructing a trainer."""

    def __init__(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.config = checkpoint["env_config"]
        self.weights = checkpoint["policy_state_dict"]
        self.mask = self.weights["network"] > 0
        self.layers = [key[:-7] for key in self.weights
                       if key.startswith("policy_net.") and key.endswith(".weight")]
        self.layers.sort(key=lambda name: int(name.split(".")[-1]))

    @lru_cache(maxsize=4096)
    def distribution(self, queues):
        w = self.weights
        q = torch.tensor(queues, dtype=torch.float32)
        x = (q - w["mean_queue_length"]) / (w["std_queue_length"] + 1e-8)
        for layer in self.layers:
            x = torch.tanh(torch.nn.functional.linear(
                x, w[layer + ".weight"], w[layer + ".bias"]))
        scores = torch.nn.functional.linear(x, w["action_net.weight"],
                                            w["action_net.bias"]).reshape(self.mask.shape)
        busy = self.mask & (q > 0)
        valid = torch.where(busy.any(1, keepdim=True), busy, self.mask)
        probs = scores.masked_fill(~valid, -torch.inf).softmax(1).double().numpy()
        probs /= probs.sum(1, keepdims=True)
        cdf = probs.cumsum(1)
        if not np.isfinite(cdf).all():
            raise ValueError("Invalid action probabilities")
        return probs, cdf

    def sample(self, queues, uniforms):
        probs, cdf = self.distribution(tuple(queues))
        actions = (cdf <= (uniforms * cdf[:, -1])[:, None]).sum(1)
        return actions.tolist(), probs


class Model:
    def __init__(self, config):
        if config["lam_type"] not in ("constant", "hyper"):
            raise ValueError("Stationary sampling requires time-independent arrivals")
        self.env = load_rl_p_env(copy.deepcopy(config), 1., 1, 0, "WC", "cpu")
        env = self.env
        pool = config.get("num_pool", 1)
        self.network = env.network[0].repeat_interleave(pool, 0)
        self.mu = env.mu[0].repeat_interleave(pool, 0).tolist()
        self.h = env.h.tolist()
        self.delta = env.queue_event_options.int().tolist()
        self.initial = config.get("init_queues") or [0] * env.q
        self.zero_time = torch.zeros(1, 1)

    def reset(self, queues, seed):
        self.env.seed = seed
        self.env.reset(init_queues=torch.tensor([queues]))
        _, _, jobs, arrivals = self.env.env_state
        loads = [[float(job[0, i]) for job in line] for i, line in enumerate(jobs)]
        return arrivals[0].tolist(), loads


class PathState:
    def __init__(self, model, initial, seed):
        self.model = model
        self.arrivals, self.loads = copy.deepcopy(initial)
        self.cost = 0.
        # Both paths construct identical independent streams. Only an actual
        # draw for this queue and kind advances its ordinal.
        self.streams = [np.random.default_rng(s) for s in
                        np.random.SeedSequence(seed).spawn(2 * len(self.loads))]

    def queues(self):
        return tuple(map(len, self.loads))

    def draw(self, i, service):
        env = self.model.env
        env.state = self.streams[2 * i + int(service)]
        sampler = env.draw_service if service else env.draw_inter_arrivals
        return float(sampler(self.model.zero_time)[0, i])

    def plan(self, actions):
        # The fastest assigned server serves the oldest job in each queue.
        rates = defaultdict(list)
        for server, i in enumerate(actions):
            if self.loads[i]:
                rates[i].append(self.model.mu[server][i])
        work = [(i, j, rate) for i, speeds in sorted(rates.items())
                for j, rate in enumerate(sorted(speeds, reverse=True)[:len(self.loads[i])])
                if rate > 0]
        i = int(np.argmin(self.arrivals))
        event = (self.arrivals[i], i, None)
        for i, j, rate in work:
            dt = self.loads[i][j] / rate
            if dt < event[0]:
                event = (dt, len(self.loads) + i, j)
        if not math.isfinite(event[0]):
            raise RuntimeError("No finite event")
        return event, work

    def advance(self, dt, plan):
        (wait, row, job), work = plan
        rate = sum(h * len(line) for h, line in zip(self.model.h, self.loads))
        self.cost += dt * rate
        self.arrivals = [t - dt for t in self.arrivals]
        for i, j, speed in work:
            self.loads[i][j] = max(0., self.loads[i][j] - dt * speed)
        if wait == dt:
            delta = self.model.delta[row]
            if job is None:
                self.arrivals[row] = self.draw(row, False) if any(delta) else 1e8
            else:
                self.loads[row - len(self.loads)].pop(job)
            for i, change in enumerate(delta):
                if change == 1:
                    self.loads[i].append(self.draw(i, True))
        return rate

    def snapshot(self):
        return dict(queues=self.queues(), cost=self.cost,
                    arrivals=[t if math.isfinite(t) else None for t in self.arrivals],
                    loads=[line.copy() for line in self.loads])


def stationary(args, model, actor, cache, rng):
    if cache.exists():
        return json.loads(cache.read_text())
    initial = model.reset(model.initial, int(rng.integers(2**32)))
    state = PathState(model, initial, int(rng.integers(2**63)))
    durations = defaultdict(float)
    for step in range(args.stationary_length):
        queues = state.queues()
        actions, _ = actor.sample(queues, rng.random(len(model.mu)))
        plan = state.plan(actions)
        dt = plan[0][0]
        if step >= args.transient:
            durations[queues] += dt
        state.advance(dt, plan)
    data = list(durations.items())
    save(cache, data)
    return data


def compare(model, actors, queues, rng, limit):
    # Preserve the original seed order for pdl_after_meeting replay.
    reset_seed = int(rng.integers(2**32))
    seed = int(rng.integers(2**63))
    uniforms = rng.random(len(model.mu))
    choices = [actor.sample(queues, uniforms) for actor in actors]
    if choices[0][0] == choices[1][0]:
        return 0., "same_action", [], 0.
    initial = model.reset(queues, reset_seed)
    paths = [PathState(model, initial, seed) for _ in range(2)]
    trace = []
    elapsed = 0.
    difference = 0.
    while True:
        if trace:
            uniforms = rng.random(len(model.mu))
            choices = [actors[1].sample(p.queues(), uniforms) for p in paths]
        plans = [p.plan(choice[0]) for p, choice in zip(paths, choices)]
        dt = min(plan[0][0] for plan in plans)
        elapsed += dt
        step = dict(dt=dt, time=elapsed, uniforms=uniforms.tolist())
        rates = []
        for name, p, (action, probs), plan in zip(
                ("baseline", "comparison"), paths, choices, plans):
            before = p.snapshot()
            rates.append(p.advance(dt, plan))
            step[name] = dict(before=before, actions=action, probabilities=probs.tolist(),
                              candidate=plan[0], allocation=plan[1],
                              fired=plan[0][0] == dt, after=p.snapshot())
        trace.append(step)
        # Subtract rates before integration to cancel common costs exactly.
        difference += dt * (rates[1] - rates[0])
        if paths[0].queues() == paths[1].queues():
            return difference, "met", trace, elapsed
        if limit and len(trace) >= limit:
            return None, "truncated", trace, elapsed


def init_worker(files):
    global worker_model, worker_actors
    torch.set_num_threads(1)
    worker_actors = [Actor(path) for path in files]
    worker_model = Model(worker_actors[0].config)


@torch.inference_mode()
def sample_pair(job, model=None, actors=None):
    if model is None:
        model, actors = worker_model, worker_actors
    n, state_sample, action_sample, queues, seed, limit = job
    rng = np.random.default_rng([seed, 2, n])
    value, reason, trace, elapsed = compare(model, actors, queues, rng, limit)
    record = dict(sample=n, state_sample=state_sample, action_sample=action_sample,
                  queues=queues, difference=value, reason=reason,
                  steps=len(trace), elapsed=elapsed)
    return record, trace if value else None


def write_results(samples, result, output, count):
    last_save = time.monotonic()
    for record, trace in samples:
        n = record["sample"]
        result["attempted"] = n
        if record["reason"] == "same_action":
            result["same_action"] += 1
        elif record["reason"] == "truncated":
            result["discarded"] += 1
        else:
            if trace is not None:
                record["trace"] = f"sample_{n:06d}.json"
                save(output.parent / record["trace"], trace)
            result["records"].append(record)
            result["sum"] += record["difference"]
        total = result["sum"]
        result["winner"] = "baseline" if total > 0 else "comparison" if total < 0 else "undetermined"
        result["complete"] = n == count
        if n == count or n % max(1, count // 100) == 0 or time.monotonic() - last_save >= 1:
            save(output, result)
            last_save = time.monotonic()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy_dir", required=True, type=Path)
    parser.add_argument("--indices", required=True, type=int, nargs=2,
                        metavar=("BASELINE", "COMPARISON"))
    parser.add_argument("--stationary_length", type=int, default=100000)
    parser.add_argument("--transient", type=int, default=10000)
    parser.add_argument("--sample_number", type=int, default=1000)
    parser.add_argument("--sample_action_number", type=int, default=1,
                        help="Independent coupled first-action draws per sampled state")
    parser.add_argument("--cpus", type=int, default=1,
                        help="Maximum parallel sample workers (default: 1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, help="Discard pairs still unmatched after this many joint steps")
    args = parser.parse_args()
    if args.cpus < 1 or args.sample_action_number < 1:
        parser.error("--cpus and --sample_action_number must be positive")
    if not 0 <= args.transient < args.stationary_length:
        parser.error("Require 0 <= transient < stationary_length")
    if args.sample_number < 1 or args.seed < 0 or min(args.indices) < 0 or (
            args.max_steps is not None and args.max_steps < 1):
        parser.error("Counts must be positive and seeds and indices nonnegative")
    torch.set_num_threads(1)
    files = [args.policy_dir / f"original_{i:06d}.pt" for i in args.indices]
    actors = [Actor(path) for path in files]
    if actors[0].config != actors[1].config:
        parser.error("Checkpoint environments differ")
    model = Model(actors[0].config)
    if any(not torch.equal(a.mask, model.network > 0) for a in actors):
        parser.error("Checkpoint and environment server masks differ")
    base, other = args.indices
    root = args.policy_dir / "pdl"
    folder = root / f"{base:06d}_vs_{other:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(files[0].read_bytes()).hexdigest()[:16]
    cache = root / (f"stationary_{base:06d}_{digest}_{args.stationary_length}_"
                    f"{args.transient}_{args.seed}.json")
    output = folder / "results.json"
    print("Loading" if cache.exists() else "Generating", cache, flush=True)
    data = stationary(args, model, actors[0], cache, np.random.default_rng([args.seed, 0]))
    states, weights = zip(*data)
    cdf = np.cumsum(weights)
    rng = np.random.default_rng([args.seed, 1])
    count = args.sample_number * args.sample_action_number
    workers = min(args.cpus, os.cpu_count() or 1, count)
    result = dict(parameters=dict(vars(args), policy_dir=str(args.policy_dir)), workers=workers,
                  cache=cache.name, records=[], attempted=0, same_action=0,
                  discarded=0, sum=0., winner=None, complete=False)
    save(output, result)
    # Sample states centrally and use independent per-index trajectory seeds.
    # Ordered delivery keeps floating-point sums and trace names reproducible.
    indices = np.searchsorted(cdf, rng.random(args.sample_number) * cdf[-1], side="right")
    jobs = (((s - 1) * args.sample_action_number + a, s, a, states[i], args.seed, args.max_steps)
            for s, i in enumerate(indices, 1) for a in range(1, args.sample_action_number + 1))
    if workers == 1:
        samples = (sample_pair(job, model, actors) for job in jobs)
        write_results(samples, result, output, count)
    else:
        with mp.get_context("spawn").Pool(workers, init_worker, (files,)) as pool:
            write_results(pool.imap(sample_pair, jobs, chunksize=min(32, max(1, count // (workers * 8)))),
                          result, output, count)
    print(output, result["sum"], result["winner"], "retained", len(result["records"]),
          "same action", result["same_action"], "discarded", result["discarded"])


if __name__ == "__main__":
    main()
