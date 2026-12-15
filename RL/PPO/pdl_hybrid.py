"""One uniformized transition followed by customer-coupled QGym paths.

The first holding costs cancel because the initial queues coincide. Differences
are comparison minus baseline, in integrated QGym holding-cost units. Elapsed
time starts immediately after the uniformized transition.
"""
import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from RL.PPO import pdl
from RL.utils.uniformized_env import UniformizedEnv


class CustomerPath(pdl.PathState):
    """Share immutable customer data, but maintain path-local residual work."""

    def __init__(self, model, arrivals, customers, loads, work):
        self.model = model
        self.cost = 0.
        self.arrivals = arrivals.copy()
        self.customers = [line.copy() for line in customers]
        self.loads = [line.copy() for line in loads]
        self.next_id = 1 + sum(map(len, customers))
        # Same sequence indexed by customer ID, with a separate cursor per path.
        self.work = copy.deepcopy(work)

    def external_arrival(self, queue):
        requirements = tuple(self.work.exponential(size=len(self.loads)).tolist())
        self.enqueue(queue, (self.next_id, requirements))
        self.next_id += 1

    def enqueue(self, queue, customer):
        self.customers[queue].append(customer)
        self.loads[queue].append(customer[1][queue])

    def complete(self, queue, position):
        customer = self.customers[queue].pop(position)
        self.loads[queue].pop(position)
        delta = self.model.delta[len(self.loads) + queue]
        if 1 in delta:
            self.enqueue(delta.index(1), customer)

    def advance_joint(self, dt, plan, arrival):
        (wait, row, job), work = plan
        rate = sum(h * len(line) for h, line in zip(self.model.h, self.loads))
        self.cost += dt * rate
        self.arrivals = [t - dt for t in self.arrivals]
        for queue, pos, speed in work:
            self.loads[queue][pos] = max(0., self.loads[queue][pos] - speed * dt)
        if wait == dt:
            if job is not None:
                self.complete(row - len(self.loads), job)
            else:
                self.arrivals[row] = arrival
                if any(self.model.delta[row]):
                    self.external_arrival(self.model.delta[row].index(1))
        return rate

    def snapshot(self):
        result = super().snapshot()
        result["customer_ids"] = [[c[0] for c in line] for line in self.customers]
        result["next_id"] = self.next_id
        return result


def validate_routes(env):
    # A customer's load vector has one independent component per queue.
    # The supported reentrant networks revisit servers via distinct queues.
    for row in env.delta[:env.q]:
        if row.count(1) > 1 or -1 in row:
            raise ValueError("An external event must create at most one customer")
    destinations = []
    for j, row in enumerate(env.delta[env.q:]):
        if row[j] != -1 or row.count(-1) != 1 or row.count(1) > 1:
            raise ValueError("A completion must route one customer or exit")
        destinations.append(row.index(1) if 1 in row else None)
    for start in range(env.q):
        seen = set()
        j = start
        while j is not None:
            if j in seen:
                raise ValueError("Repeated visits to the same queue require per-visit loads")
            seen.add(j)
            j = destinations[j]


def initial_paths(model, env, record, reset, work):
    # Label the common predecessor in queue and FIFO order before applying
    # the event. Only an external arrival consumes a new ID.
    initial = record["queues"]
    arrivals, loads = model.reset(initial, int(reset.generate_state(1)[0]))
    customers = []
    customer_id = 0
    for j, line in enumerate(loads):
        customers.append([])
        for residual in line:
            customer_id += 1
            requirements = work.exponential(size=env.q).tolist()
            requirements[j] = residual
            customers[j].append((customer_id, tuple(requirements)))
    paths = [CustomerPath(model, arrivals, customers, loads, work) for _ in range(2)]
    event = record["event"]
    j = event["queue"]
    for path, action, expected in zip(paths, record["first_actions"], record["next_queues"]):
        if event["kind"] == "arrival":
            if tuple(expected) != tuple(initial):
                path.external_arrival(model.delta[j].index(1))
        else:
            assigned = env.assigned(initial, action, j)
            if event["server"] in assigned:
                path.complete(j, assigned.index(event["server"]))
        if path.queues() != tuple(expected):
            raise RuntimeError("Customer routing disagrees with the uniformized transition")
    return paths


def continue_pair(model, policy, env, states, seed, limit, record, trace, meeting):
    reset, work_seed, arrival_seed, action_seed = seed.spawn(4)
    work = np.random.default_rng(work_seed)
    arrivals = np.random.default_rng(arrival_seed)
    action_rng = np.random.default_rng(action_seed)
    paths = initial_paths(model, env, record, reset, work)
    if trace is not None:
        record["initial_paths"] = [p.snapshot() for p in paths]
    elapsed = difference = 0.
    steps = 1
    while limit is None or steps < limit:
        # Both paths reconsider service at every joint event, including the
        # path whose queues did not change. Never redraw an interrupted load.
        u = action_rng.random(env.s)
        actions = [policy.sample(state, u)[0] for state in states]
        plans = [p.plan(a) for p, a in zip(paths, actions)]
        dt = min(plan[0][0] for plan in plans)
        arrival = None
        wait, row, job = plans[0][0]
        if wait == dt and job is None:
            # Share the clock even when the two next customer IDs differ.
            if any(model.delta[row]):
                arrival = float(arrivals.exponential() / env.arrivals[row])
            else:
                arrival = 1e8
        rates = [p.advance_joint(dt, plan, arrival) for p, plan in zip(paths, plans)]
        difference += dt * (rates[1] - rates[0])
        elapsed += dt
        steps += 1
        after = [p.queues() for p in paths]
        if trace is not None:
            tick = dict(step=steps, dt=dt, elapsed=elapsed, actions=actions, uniforms=u.tolist(),
                        fired=[plan[0][0] == dt for plan in plans],
                        baseline=paths[0].snapshot(), comparison=paths[1].snapshot())
            trace.write(json.dumps(tick, allow_nan=False) + "\n")
        if after[0] == after[1]:
            if "first_queue_meeting" not in record:
                record["first_queue_meeting"] = dict(steps=steps, elapsed=elapsed, difference=difference)
            # Arrival clocks are shared and actions will be redrawn together.
            if meeting == "queues" or (paths[0].customers == paths[1].customers
                                       and paths[0].loads == paths[1].loads):
                return dict(record, reason="met", steps=steps, elapsed=elapsed,
                            difference=difference, meeting=after[0],
                            costs=[p.cost for p in paths])
        states = after
    return dict(record, reason="truncated", steps=steps, elapsed=elapsed, difference=None)


@torch.inference_mode()
def sample(job, model, actors, env, args, folder):
    n, queues = job
    state_id, draw_id = divmod(n - 1, args.sample_action_number)
    record = dict(sample=n, state_sample=state_id + 1, action_sample=draw_id + 1,
                  queues=queues, steps=0, elapsed=0., difference=0.)
    # Same first two draws as pdl_uniformized.py for the same sample ID.
    rng = np.random.default_rng([args.seed, 2, n])
    uniforms = rng.random(env.s)
    actions = [actor.sample(queues, uniforms)[0] for actor in actors]
    if n in args.trace_samples:
        record.update(first_actions=actions, first_uniforms=uniforms.tolist())
    if actions[0] == actions[1]:
        return dict(record, reason="same_action")
    mark = rng.random()
    event = env.candidate(mark)
    states = [env.step(queues, a, event)[0] for a in actions]
    record.update(steps=1, first_actions=actions, event=event._asdict(),
                  event_uniform=mark, next_queues=states)
    if states[0] == states[1]:
        return dict(record, reason="same_next_state")
    if args.max_steps == 1:
        return dict(record, reason="truncated", difference=None)
    if n in args.trace_samples:
        record["trace"] = f"sample_{n:06d}.jsonl"
        stream = (folder / record["trace"]).open("w")
    else:
        stream = nullcontext()
    with stream as trace:
        return continue_pair(model, actors[1], env, states, np.random.SeedSequence([args.seed, 3, n]),
                             args.max_steps, record, trace, args.meeting)


def initialize(files, env, args, folder):
    global worker
    pdl.init_worker(files)
    worker = (pdl.worker_model, pdl.worker_actors, env, args, folder)


def run_worker(job):
    return sample(job, *worker)


def replay(report, policy_dir, index, folder):
    """Recover a single attempt using the original cache, checkpoints and seed."""
    if not 1 <= index <= report["attempted"]:
        raise ValueError(f"Sample {index} has not been attempted")
    params = argparse.Namespace(**report["parameters"])
    params.trace_samples = [index]
    files = [policy_dir / f"original_{i:06d}.pt" for i in params.indices]
    cache = policy_dir / "pdl" / report["cache"]
    if [hashlib.sha256(f.read_bytes()).hexdigest() for f in [*files, cache]] != report["sha256"]:
        raise ValueError("Replay requires the original policy checkpoints and stationary cache")
    states, weights = zip(*json.loads(cache.read_text()))
    cdf = np.cumsum(weights)
    rng = np.random.default_rng([params.seed, 1])
    # Each float64 draw in the original vector uses one PCG64 output.
    rng.bit_generator.advance((index - 1) // params.sample_action_number)
    queues = states[np.searchsorted(cdf, rng.random() * cdf[-1], side="right")]
    torch.set_num_threads(1)
    actors = [pdl.Actor(f) for f in files]
    env = UniformizedEnv(actors[0].config)
    model = pdl.Model(actors[0].config)
    folder.mkdir(parents=True, exist_ok=True)
    row = sample((index, queues), model, actors, env, params, folder)
    expected = next((r["difference"] for r in report["records"] if r["sample"] == index), 0.)
    if index in report["discarded_ids"]:
        valid = row["reason"] == "truncated"
    else:
        valid = row["difference"] is not None and math.isclose(
            row["difference"], expected, rel_tol=1e-9, abs_tol=1e-10)
    if not valid:
        raise ValueError(f"Replay of sample {index} disagrees with the saved result")
    return row


def collect(samples, report, output, count):
    last = time.monotonic()
    for row in samples:
        n = row["sample"]
        report["attempted"] = n
        reason = row["reason"]
        if reason == "truncated":
            report["discarded"] += 1
            report["discarded_ids"].append(n)
        else:
            report[reason] += 1
            if row["difference"] != 0:
                report["records"].append(dict(sample=n, difference=row["difference"]))
            report["sum"] += row["difference"]
        if n == count or n % max(1, count // 20) == 0 or time.monotonic() - last >= 30:
            total = report["sum"]
            report["complete"] = n == count
            report["winner"] = "baseline" if total > 0 else "comparison" if total < 0 else "undetermined"
            pdl.save(output, report)
            last = time.monotonic()
            print(f"{n}/{count} sum={total:g} discarded={report['discarded']}", flush=True)
    print(output, report["winner"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy_dir", required=True, type=Path)
    parser.add_argument("--indices", type=int, nargs=2, required=True, metavar=("BASE", "OTHER"))
    parser.add_argument("--stationary_length", type=int, default=100000)
    parser.add_argument("--transient", type=int, default=10000)
    parser.add_argument("--sample_number", type=int, default=1000)
    parser.add_argument("--sample_action_number", type=int, default=1)
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--meeting", choices=("customers", "queues"), default="customers",
                        help="Match ordered customer identities and residual loads, or queue lengths only")
    parser.add_argument("--max_steps", type=int, help="Discard unmatched pairs after N steps including the first tick")
    parser.add_argument("--trace_samples", type=int, nargs="+", default=[],
                        help="Save detailed QGym steps for these 1-based sample IDs")
    parser.add_argument("--replay", type=int, help="Reconstruct a saved sample ID without rerunning the experiment")
    args = parser.parse_args()
    a, b = args.indices
    folder = args.policy_dir / "pdl_hybrid" / f"{a:06d}_vs_{b:06d}"
    output = folder / "results.json"
    if args.replay is not None:
        report = json.loads(output.read_text())
        if report.get("format") != "hybrid-sparse-v1" or report["parameters"]["indices"] != args.indices:
            parser.error("Expected matching compact hybrid results")
        target = folder / "replay"
        row = replay(report, args.policy_dir, args.replay, target)
        summary = target / f"sample_{args.replay:06d}.json"
        pdl.save(summary, row)
        print(summary)
        if "trace" in row:
            print(target / row["trace"])
        return
    count = args.sample_number * args.sample_action_number
    if not 0 <= args.transient < args.stationary_length or min(args.seed, *args.indices) < 0:
        parser.error("Require nonnegative seed and indices and 0 <= transient < stationary_length")
    if min(args.cpus, args.sample_number, args.sample_action_number) < 1 or (
            args.max_steps is not None and args.max_steps < 1):
        parser.error("Counts and step limits must be positive")
    if any(n < 1 or n > count for n in args.trace_samples):
        parser.error("Trace IDs must be within the attempted sample range")
    torch.set_num_threads(1)
    files = [args.policy_dir / f"original_{i:06d}.pt" for i in args.indices]
    actors = [pdl.Actor(path) for path in files]
    env = UniformizedEnv(actors[0].config)
    validate_routes(env)
    if actors[0].config != actors[1].config or any(
            not np.array_equal(a.mask.numpy(), env.network) for a in actors):
        parser.error("Checkpoint environments or network masks differ")
    model = pdl.Model(actors[0].config)
    hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
    digest = hashes[0][:16]
    cache = args.policy_dir / "pdl" / (
        f"stationary_{a:06d}_{digest}_{args.stationary_length}_{args.transient}_{args.seed}.json")
    cache.parent.mkdir(exist_ok=True)
    print("Loading" if cache.exists() else "Generating", cache, flush=True)
    data = pdl.stationary(args, model, actors[0], cache, np.random.default_rng([args.seed, 0]))
    states, weights = zip(*data)
    cdf = np.cumsum(weights)
    rng = np.random.default_rng([args.seed, 1])
    indices = np.searchsorted(cdf, rng.random(args.sample_number) * cdf[-1], side="right")
    jobs = ((n + 1, states[indices[n // args.sample_action_number]]) for n in range(count))
    workers = min(args.cpus, os.cpu_count() or 1, count)
    folder.mkdir(parents=True, exist_ok=True)
    parameters = {k: vars(args)[k] for k in ("indices", "stationary_length", "transient",
                  "seed", "sample_number", "sample_action_number", "meeting", "max_steps")}
    report = dict(format="hybrid-sparse-v1", parameters=parameters,
                  sha256=hashes + [hashlib.sha256(cache.read_bytes()).hexdigest()],
                  discarded_ids=[],
                  coupling="customer_identity",
                  cache=cache.name, workers=workers, B=env.B, attempted=0, same_action=0,
                  same_next_state=0, met=0, discarded=0, records=[], sum=0., winner=None,
                  complete=False, path_order=["baseline", "comparison"])
    pdl.save(output, report)
    if workers == 1:
        collect((sample(job, model, actors, env, args, folder) for job in jobs), report, output, count)
    else:
        with mp.get_context("spawn").Pool(workers, initialize, (files, env, args, folder)) as pool:
            collect(pool.imap(run_worker, jobs), report, output, count)


if __name__ == "__main__":
    main()
