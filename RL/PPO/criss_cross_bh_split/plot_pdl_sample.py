"""Plot QGym, uniformization and hybrid paths. Example: python plot_pdl_sample.py --sample_index 11137"""
import argparse
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PATHS = ("baseline", "comparison")


def read_record(folder, index, replay_dir=None):
    with (folder / "results.json").open() as stream:
        results = json.load(stream)
    if results.get("format") == "hybrid-sparse-v1":
        sys.path.insert(0, str(ROOT.parents[2]))
        from RL.PPO import pdl_hybrid
        if index in results["discarded_ids"]:
            raise ValueError(f"Hybrid sample {index} was discarded at the step limit")
        row = pdl_hybrid.replay(results, ROOT, index, replay_dir)
        if "trace" in row:
            row["trace"] = str((replay_dir / row["trace"]).resolve())
        return results["parameters"], row
    # QGym omits identical actions and discarded pairs, so IDs can have gaps.
    row = next((r for r in results["records"] if r["sample"] == index), None)
    if row is None:
        raise ValueError(f"Sample {index} was not retained in {folder}")
    return results["parameters"], row


def replay(method, params, row):
    """Rebuild only the requested path pair, without modifying the experiment."""
    sys.path.insert(0, str(ROOT.parents[2]))
    import numpy as np
    import torch
    from RL.PPO import pdl, pdl_uniformized

    torch.set_num_threads(1)
    files = [ROOT / f"original_{i:06d}.pt" for i in params["indices"]]
    n, q, seed = row["sample"], tuple(row["queues"]), params["seed"]
    with torch.inference_mode():
        if method == "pdl":
            actors = [pdl.Actor(f) for f in files]
            model = pdl.Model(actors[0].config)
            rng = np.random.default_rng([seed, 2, n])
            _, _, trace, _ = pdl.compare(model, actors, q, rng, row["steps"])
        else:
            policies = [pdl_uniformized.Policy(f) for f in files]
            env = pdl_uniformized.UniformizedEnv(policies[0].config)
            _, trace = pdl_uniformized.pair(env, policies, (n, q, seed, row["steps"]))
    return trace


def hybrid_points(folder, params, row):
    """Yield the two queue vectors at each physical time after the first tick."""
    states = [tuple(q) for q in row.get("next_queues", [row["queues"]] * 2)]
    yield 0., states
    if row["steps"] <= 1:
        return
    def points(path):
        with path.open() as stream:
            for line in stream:
                tick = json.loads(line)
                yield tick["elapsed"], [tuple(tick[side]["queues"]) for side in PATHS]

    if row.get("trace") and (folder / row["trace"]).is_file():
        yield from points(folder / row["trace"])
        return

    print(f"Replaying hybrid sample {row['sample']}")
    sys.path.insert(0, str(ROOT.parents[2]))
    import torch
    from RL.PPO import pdl, pdl_hybrid

    torch.set_num_threads(1)
    actors = [pdl.Actor(ROOT / f"original_{i:06d}.pt") for i in params["indices"]]
    model = pdl.Model(actors[0].config)
    env = pdl_hybrid.UniformizedEnv(actors[0].config)
    args = argparse.Namespace(**params)
    args.trace_samples = [row["sample"]]
    args.max_steps = row["steps"]
    # Use the evaluator's own trace writer without touching the original run.
    with TemporaryDirectory() as temp:
        job = (row["sample"], tuple(row["queues"]))
        replayed = pdl_hybrid.sample(job, model, actors, env, args, Path(temp))
        if (replayed["reason"] != "met" or replayed["first_actions"] != row["first_actions"]
                or replayed["next_queues"] != states):
            raise ValueError(f"Hybrid replay differs from sample {row['sample']}")
        yield from points(Path(temp) / replayed["trace"])


def hybrid_series(folder, params, row):
    x = []
    totals = {side: [] for side in PATHS}
    for elapsed, states in hybrid_points(folder, params, row):
        x.append(elapsed)
        for side, state in zip(PATHS, states):
            totals[side].append(sum(state))
    diff = math.fsum((b - a) * (right - left) for a, b, left, right in
                     zip(x, x[1:], totals["baseline"], totals["comparison"]))
    if (len(x) != max(1, row["steps"]) or states[0] != states[1]
            or ("meeting" in row and states[0] != tuple(row["meeting"]))
            or not math.isclose(x[-1], row["elapsed"], rel_tol=1e-9, abs_tol=1e-9)
            or not math.isclose(diff, row["difference"], rel_tol=1e-8, abs_tol=1e-8)):
        raise ValueError(f"Hybrid sample {row['sample']} does not match the saved result")
    return x, totals


def series(method, folder, params, row):
    if method == "pdl_hybrid":
        return hybrid_series(folder, params, row)
    index = row["sample"]
    trace_file = folder / row.get("trace", f"sample_{index:06d}.json")
    if row["steps"] == 0:
        trace = []
    elif trace_file.is_file():
        trace = json.loads(trace_file.read_text())
    else:
        print(f"Replaying {method} sample {index}")
        trace = replay(method, params, row)
    if trace is None or len(trace) != row["steps"]:
        raise ValueError(f"No matching trajectory for {method} sample {index}")

    x = [0]
    totals = {side: [sum(row["queues"])] for side in PATHS}
    previous = {side: row["queues"] for side in PATHS}
    for k, tick in enumerate(trace, 1):
        x.append(tick["time"] if method == "pdl" else k)
        for side in PATHS:
            before, after = tick[side]["before"], tick[side]["after"]
            if method == "pdl":
                before, after = before["queues"], after["queues"]
            if tuple(before) != tuple(previous[side]):
                raise ValueError(f"Unexpected {method} state at step {k}")
            previous[side] = after
            totals[side].append(sum(after))

    # In criss_cross_bh, all three holding-cost coefficients equal one.
    diff = math.fsum((x[i+1] - x[i]) * (totals["comparison"][i] - totals["baseline"][i])
                     for i in range(len(trace)))
    if (not math.isclose(diff, row["difference"], rel_tol=1e-8, abs_tol=1e-8)
            or tuple(previous["baseline"]) != tuple(previous["comparison"])):
        raise ValueError(f"{method} sample {index} does not match the saved result")
    return x, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample_index", type=int, default=11137, help="One-based sample ID from results.json")
    parser.add_argument("--indices", type=int, nargs=2, default=[20, 30])
    parser.add_argument("--show", action="store_true", help="Also open all three figures interactively")
    args = parser.parse_args()
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    a, b = args.indices
    pair = f"{a:06d}_vs_{b:06d}"
    output = ROOT / "pdl_plots" / pair
    initial = None
    for method, label, xlabel in [("pdl", "QGym", "Physical time"),
                                  ("pdl_uniformized", "Uniformization", "Step"),
                                  ("pdl_hybrid", "Hybrid", "Physical time since the first uniformized transition")]:
        folder = ROOT / method / pair
        with TemporaryDirectory() as temp:
            params, row = read_record(folder, args.sample_index, Path(temp))
            if params["indices"] != args.indices:
                raise ValueError(f"Unexpected policy indices in {folder}")
            if initial is not None and row["queues"] != initial:
                print("Warning: the methods have different initial queue states for this ID.")
            initial = row["queues"]
            x, totals = series(method, folder, params, row)
        fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
        for side, policy, color, style in zip(PATHS, (a, b), ("#17569b", "#cb4918"), ("-", "--")):
            ax.step(x, totals[side], where="post", color=color, linestyle=style,
                    linewidth=1.6, label=f"{side.title()} (policy {policy} first)")
            ax.scatter(x[-1], totals[side][-1], color=color, s=22, zorder=3)
        ax.set_title(f"{label}   |   Sample {args.sample_index}   |   Initial queues {tuple(initial)}"
                     f"   |   Cost difference {row['difference']:+.6g}")
        ax.set(xlabel=xlabel, ylabel="Total queue length (Q1 + Q2 + Q3)")
        ax.set_xlim(0, x[-1] or 1)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if method == "pdl_uniformized":
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=.22)
        ax.legend()
        output.mkdir(parents=True, exist_ok=True)
        filename = output / f"sample_{args.sample_index:06d}_{label.lower()}.png"
        fig.savefig(filename, dpi=200)
        print(filename)
        if not args.show:
            plt.close(fig)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
