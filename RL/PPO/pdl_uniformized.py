"""Compare ZO checkpoints using time-weighted initial states and uniformized pairs.

Example: python pdl_uniformized.py --policy_dir criss_cross_bh_split --indices 20 30 --cpus 4
Costs are summed per tick, as in equation (2.6) of arXiv:2008.01644.
"""
import argparse
import copy
import math
import hashlib
import json
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from RL.utils.uniformized_env import UniformizedEnv


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as stream:
        stream.write(json.dumps(obj, allow_nan=False, separators=(",", ":")))
    temp.replace(path)


class Policy:
    def __init__(self, filename):
        # ZO training checkpoints contain metadata in addition to tensors.
        checkpoint = torch.load(filename, weights_only=False, map_location="cpu")
        self.config = checkpoint["env_config"]
        params = checkpoint["policy_state_dict"]
        self.mask = params["network"].bool()
        self.center = params["mean_queue_length"]
        self.scale = params["std_queue_length"] + 1e-8
        self.layers = [(params[key + ".weight"], params[key + ".bias"])
                       for key in ("policy_net.0", "policy_net.2", "policy_net.4", "action_net")]

    @lru_cache(maxsize=32768)
    @torch.inference_mode()
    def distribution(self, state):
        q = torch.tensor(state, dtype=torch.float32)
        x = (q - self.center) / self.scale
        for weight, bias in self.layers[:-1]:
            x = torch.tanh(torch.nn.functional.linear(x, weight, bias))
        logits = torch.nn.functional.linear(x, *self.layers[-1]).view_as(self.mask)
        eligible = self.mask & q.gt(0)
        idle = ~eligible.any(dim=1)
        eligible[idle] = self.mask[idle]
        p = logits.masked_fill(~eligible, -torch.inf).softmax(-1).double().numpy()
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite policy probabilities")
        p /= p.sum(axis=1, keepdims=True)
        return p, p.cumsum(axis=1)

    def choose(self, state, uniforms):
        p, cdf = self.distribution(state)
        action = (cdf <= (uniforms * cdf[:, -1])[:, None]).sum(axis=1)
        return action.tolist(), p


# Continuous-time stationary sampling from pdl.py. Uniformization starts in pair().
class Model:
    def __init__(self, config):
        if config["lam_type"] not in ("constant", "hyper"):
            raise ValueError("Stationary sampling requires time-independent arrivals")
        from RL.utils.rl_env import load_rl_p_env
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


def stationary(args, actor, cache, rng):
    if cache.exists():
        return json.loads(cache.read_text())
    model = Model(actor.config)
    initial = model.reset(model.initial, int(rng.integers(2**32)))
    state = PathState(model, initial, int(rng.integers(2**63)))
    durations = defaultdict(float)
    for step in range(args.stationary_length):
        queues = state.queues()
        actions, _ = actor.choose(queues, rng.random(len(model.mu)))
        plan = state.plan(actions)
        dt = plan[0][0]
        if step >= args.transient:
            durations[queues] += dt
        state.advance(dt, plan)
    data = list(durations.items())
    write_json(cache, data)
    return data


def pair(env, policies, job):
    number, initial, seed, limit = job
    rng = np.random.default_rng([seed, 2, number])
    states = [initial, initial]
    costs = [0., 0.]
    trace = []
    baseline, comparison = policies
    while True:
        u = rng.random(env.s)
        left = comparison if trace else baseline
        draws = [left.choose(states[0], u), comparison.choose(states[1], u)]
        if not trace and draws[0][0] == draws[1][0]:
            reason = "same_action"
            break
        mark = rng.random()
        event = env.candidate(mark)
        tick = dict(action_uniforms=u.tolist(), event_uniform=mark, event=event._asdict())
        for i, name in enumerate(("baseline", "comparison")):
            action, probabilities = draws[i]
            after, cost, accepted = env.step(states[i], action, event)
            costs[i] += cost
            tick[name] = dict(before=states[i], actions=action, probabilities=probabilities.tolist(),
                              accepted=accepted, after=after, cost=cost, cumulative=costs[i])
            states[i] = after
        trace.append(tick)
        if states[0] == states[1]:
            reason = "met"
            break
        if limit and len(trace) >= limit:
            reason = "truncated"
            break
    diff = None if reason == "truncated" else costs[1] - costs[0]
    record = dict(sample=number, queues=initial, steps=len(trace), reason=reason, difference=diff)
    return record, trace if diff != 0 else None


def setup(env, policies):
    global worker_args
    torch.set_num_threads(1)
    worker_args = env, policies


def process(job):
    return pair(*worker_args, job)


def collect(samples, folder, result):
    output = folder / "results.json"
    count = result["parameters"]["sample_number"]
    last_save = time.monotonic()
    for record, trace in samples:
        n = record["sample"]
        if trace:
            record["trace"] = f"sample_{n:06d}.json"
            write_json(folder / record["trace"], trace)
        result["records"].append(record)
        value = record["difference"]
        if value is None:
            result["winner"] = None
            write_json(output, result)
            raise SystemExit(f"Pair {n} reached --max_steps. Incomplete run saved in {output}")
        result["sum"] += value
        total = result["sum"]
        result["winner"] = "baseline" if total > 0 else "comparison" if total < 0 else "undetermined"
        result["complete"] = n == count
        # Bound full-file rewrites while keeping long runs inspectable.
        if result["complete"] or n % max(1, count // 100) == 0 or time.monotonic() - last_save >= 1:
            write_json(output, result)
            last_save = time.monotonic()
        if n % max(1, count // 10) == 0:
            print(f"{n}/{count} pairs, sum {total:g}", flush=True)
    print(output, total, result["winner"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy_dir", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs=2, required=True, metavar=("BASE", "OTHER"))
    parser.add_argument("--stationary_length", type=int, default=100000)
    parser.add_argument("--transient", type=int, default=10000)
    parser.add_argument("--sample_number", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--max_steps", type=int, help="Optional limit in uniformized ticks")
    args = parser.parse_args()
    if not 0 <= args.transient < args.stationary_length:
        parser.error("Require 0 <= transient < stationary_length")
    if min(args.cpus, args.sample_number, args.max_steps or 1) < 1 or args.max_steps == 0:
        parser.error("Worker, sample and step counts must be positive")
    if min(args.seed, *args.indices) < 0:
        parser.error("Seed and indices must be nonnegative")
    torch.set_num_threads(1)
    files = [args.policy_dir / f"original_{i:06d}.pt" for i in args.indices]
    policies = [Policy(f) for f in files]
    if policies[0].config != policies[1].config:
        parser.error("Environment configurations differ")
    env = UniformizedEnv(policies[0].config)
    if any(not np.array_equal(p.mask.numpy(), env.network) for p in policies):
        parser.error("Policy and simulator compatibility masks differ")
    a, b = args.indices
    digest = hashlib.sha256(files[0].read_bytes()).hexdigest()[:16]
    cache = args.policy_dir / "pdl" / (
        f"stationary_{a:06d}_{digest}_{args.stationary_length}_{args.transient}_{args.seed}.json")
    print("Loading" if cache.exists() else "Generating", cache, flush=True)
    cache.parent.mkdir(exist_ok=True)
    data = stationary(args, policies[0], cache, np.random.default_rng([args.seed, 0]))
    states, weights = zip(*data)
    cdf = np.cumsum(weights)
    rng = np.random.default_rng([args.seed, 1])
    selected = np.searchsorted(cdf, rng.random(args.sample_number) * cdf[-1], side="right")
    jobs = ((n, tuple(states[i]), args.seed, args.max_steps) for n, i in enumerate(selected, 1))
    folder = args.policy_dir / "pdl_uniformized" / f"{a:06d}_vs_{b:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    workers = min(args.cpus, os.cpu_count() or 1, args.sample_number)
    result = dict(parameters=dict(vars(args), policy_dir=str(args.policy_dir)),
                  cache=str(cache), workers=workers, B=env.B, cost_units="holding cost per tick",
                  events=[dict(e._asdict(), upper=u) for e, u in zip(env.events, env.bounds)],
                  records=[], sum=0., winner=None, complete=False)
    write_json(folder / "results.json", result)
    if workers == 1:
        collect((pair(env, policies, job) for job in jobs), folder, result)
    else:
        with multiprocessing.get_context("spawn").Pool(
                workers, setup, (env, policies)) as pool:
            collect(pool.imap(process, jobs), folder, result)


if __name__ == "__main__":
    main()
