"""Continue wrong-sign pairs from an existing pdl.py results.json.

--horizon is additional physical time from each pair's first queue meeting.
--horizon_rate r instead continues for r times that pair's first meeting time.
All differences are comparison minus baseline. Summaries are conditional on
the selected sign and do not estimate the unconditional policy difference.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from RL.PPO import pdl


def selected(record, winner):
    value = record["difference"]
    return (record["reason"] == "met" and value is not None
            and (value > 0 if winner == "comparison" else value < 0))


def advance_pair(paths, policies, rng, remaining=math.inf):
    # Match pdl.compare, including resampling on both sides at every joint event.
    u = rng.random(len(paths[0].model.mu))
    actions = [policy.sample(path.queues(), u)[0]
               for path, policy in zip(paths, policies)]
    plans = [path.plan(action) for path, action in zip(paths, actions)]
    dt = min(remaining, plans[0][0][0], plans[1][0][0])
    left, right = [path.advance(dt, plan) for path, plan in zip(paths, plans)]
    return dt, dt * (right - left)


@torch.inference_mode()
def replay(job):
    record, seed, horizon, horizon_rate = job
    n = record["sample"]
    model = pdl.worker_model
    actors = pdl.worker_actors
    follow = (actors[1], actors[1])
    # Replay from reset to recover the per-queue RNG positions as well as clocks.
    rng = np.random.default_rng([seed, 2, n])
    initial = model.reset(record["queues"], int(rng.integers(2**32)))
    stream_seed = int(rng.integers(2**63))
    paths = [pdl.PathState(model, initial, stream_seed) for _ in range(2)]
    before = elapsed = 0.
    for k in range(record["steps"]):
        dt, change = advance_pair(paths, actors if k == 0 else follow, rng)
        elapsed += dt
        before += change
        met = paths[0].queues() == paths[1].queues()
        if met != (k + 1 == record["steps"]):
            raise ValueError(f"Sample {n}: first meeting differs from saved run")
    if (not math.isclose(before, record["difference"], rel_tol=1e-10, abs_tol=1e-12)
            or not math.isclose(elapsed, record["elapsed"], rel_tol=1e-10, abs_tol=1e-12)):
        raise ValueError(f"Sample {n}: replay mismatch. Check original checkpoints and seed.")

    meeting = {name: path.snapshot() for name, path in zip(("baseline", "comparison"), paths)}
    workload = [sum(b) - sum(a) for a, b in zip(paths[0].loads, paths[1].loads)]
    if horizon_rate is not None:
        horizon = horizon_rate * elapsed
        if not math.isfinite(horizon):
            raise ValueError(f"Sample {n}: continuation time overflow")
    after = duration = 0.
    intervals = 0
    while duration < horizon:
        remaining = horizon - duration
        dt, change = advance_pair(paths, follow, rng, remaining)
        after += change
        intervals += 1
        duration = horizon if dt == remaining else duration + dt
    total = before + after
    return dict(sample=n, queues=record["queues"], trace=record.get("trace"),
                meeting_time=elapsed, meeting_steps=record["steps"], meeting=meeting,
                workload_difference=workload, continuation_time=duration,
                continuation_intervals=intervals, D_before=before, D_after=after,
                D_total=total, sign_flipped=(before > 0 > total or before < 0 < total))


def collect(rows, report, output):
    records = report["records"]
    for row in rows:
        records.append(row)
        count = len(records)
        if count == report["selected"] or count % max(1, report["selected"] // 100) == 0:
            report["means"] = {key: math.fsum(r[key] for r in records) / count
                               for key in ("D_before", "D_after", "D_total")}
            report["mean_workload_difference"] = np.mean(
                [r["workload_difference"] for r in records], axis=0).tolist()
            report["sign_flips"] = sum(r["sign_flipped"] for r in records)
            report["complete"] = count == report["selected"]
            pdl.save(output, report)
        if count % max(1, report["selected"] // 10) == 0:
            print(f"{count}/{report['selected']} pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy_dir", required=True, type=Path)
    parser.add_argument("--indices", required=True, type=int, nargs=2,
                        metavar=("BASELINE", "COMPARISON"))
    parser.add_argument("--correct_winner", required=True, choices=["baseline", "comparison"],
                        help="Independent reference ranking, not the original PDL prediction")
    timing = parser.add_mutually_exclusive_group(required=True)
    timing.add_argument("--horizon", type=float, help="Fixed physical time after first meeting")
    timing.add_argument("--horizon_rate", type=float,
                        help="Continue for this multiple of each pair's first meeting time")
    parser.add_argument("--cpus", default=1, type=int)
    args = parser.parse_args()
    mode = "horizon_rate" if args.horizon_rate is not None else "horizon"
    value = getattr(args, mode)
    if not math.isfinite(value) or value < 0 or args.cpus < 1:
        parser.error("Use a finite nonnegative horizon or rate and at least one CPU")
    base, other = args.indices
    pair = f"{base:06d}_vs_{other:06d}"
    source = args.policy_dir / "pdl_qgym" / pair / "results.json"
    original = json.loads(source.read_text())
    params = original["parameters"]
    if params["indices"] != args.indices:
        parser.error("Saved policy indices differ from --indices")
    records = [r for r in original["records"] if selected(r, args.correct_winner)]
    if not records:
        parser.error("No nonzero wrong-sign pairs in the original results")
    folder = args.policy_dir / "pdl_after_meeting" / pair
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{args.correct_winner}_{mode}_{value}.json"
    files = [args.policy_dir / f"original_{i:06d}.pt" for i in args.indices]
    workers = min(args.cpus, os.cpu_count() or 1, len(records))
    report = dict(source=str(source), original_parameters=params,
                  original_complete=original["complete"], correct_winner=args.correct_winner,
                  horizon=args.horizon, horizon_rate=args.horizon_rate,
                  selected=len(records), complete=False, records=[])
    print(f"Selected {len(records)} of {len(original['records'])} pairs", flush=True)
    jobs = [(r, params["seed"], args.horizon, args.horizon_rate) for r in records]
    if workers == 1:
        pdl.init_worker(files)
        collect(map(replay, jobs), report, output)
    else:
        with mp.get_context("spawn").Pool(workers, pdl.init_worker, (files,)) as pool:
            collect(pool.imap(replay, jobs), report, output)
    print("Conditional means", report["means"])
    print(f"Sign flips {report['sign_flips']}/{len(records)}")
    print(output)


if __name__ == "__main__":
    main()
