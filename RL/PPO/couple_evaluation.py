r"""Compare baseline and coupled ZO policy evaluation from empty queues.

Lengths count simulator events, not elapsed time. Each trajectory is continuous
across units. Both methods sum info['cost'] (already integrated over each event
interval) and divide by elapsed simulation time. Coupling includes the trainer's
clock corrections, not just its random streams. Both methods use float64 event
times and service rates to avoid rounding an event past another pending clock.
The baseline retains ZO_eval's random draws and routing behavior, but is not
bit-for-bit identical to its float32 clock arithmetic.

Example (from the repository root)::

    python RL/PPO/couple_evaluation.py --policy_dir reentrant_7_split \
        --indices 0 10 20 --trajectory_number 10 --trajectory_unit_length 1000 \
        --number_of_unit 5 --random_seed 142 --cpu 8

--cpu caps trajectory worker processes (default: 1); each worker uses one
Torch CPU thread. Output ordering does not depend on worker completion order.

Outputs are couple_evaluation.csv and couple_evaluation.npy in the policy
directory. The NPY is a structured array, loadable with allow_pickle=False,
with the same columns and row order as the CSV. Existing outputs are replaced.
"""

import argparse
import copy
import csv
import gc
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import cloudpickle

from RL.PPO.ZO_trainer import EventRecorder, ZOPolicy, install_streams, make_environment, paired_step
from RL.utils.rl_env import load_rl_p_env
from main.env import Obs


RECORD_DTYPE = np.dtype([
    ('policy_index', np.int64),
    ('checkpoint', 'U64'),
    ('method', 'U8'),
    ('seed', np.int64),
    ('unit_index', np.int64),
    ('unit_start_step', np.int64),
    ('unit_end_step', np.int64),
    ('cumulative_time', np.float64),
    ('unit_time', np.float64),
    ('cumulative_cost', np.float64),
    ('unit_cost', np.float64),
    ('cumulative_average_holding_cost', np.float64),
    ('unit_average_holding_cost', np.float64),
])


def load_policy(path):
    """Load a trusted original checkpoint; saved continuation states are unused."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config, env_config = checkpoint['config'], checkpoint['env_config']
    if env_config['num_pool'] != 1:
        raise ValueError(f'{path}: baseline evaluation requires num_pool=1, as in ZO_eval.py')
    state = checkpoint['policy_state_dict']
    policy = ZOPolicy(state['network'], config['model']['scale'])
    policy.load_state_dict(state, strict=True)
    policy.eval()
    return policy, config, env_config


def evaluate_trajectory(policy, config, env_config, method, seed,
                        policy_index, checkpoint, unit_length, number_of_unit):
    """Return one record per unit without resetting the trajectory or its RNGs."""
    if method == 'baseline':
        env = load_rl_p_env(copy.deepcopy(env_config), config['env']['env_temp'],
                            1, seed, 'WC', torch.device('cpu'))
        # Casting a minimum clock to float32 can round it UP past another
        # pending event, leaving a negative residual and hence negative cost.
        # Double rates also keep dt * allocated_work from rounding to float32.
        # These are the trainer's precision safeguards, without its coupling
        # streams or routed-arrival clock correction.
        env.event_time_dtype = torch.float64
        env.mu = env.mu.double()
        # Exact argmin keeps the event indicator float32 for queue updates;
        # the differentiable surrogate otherwise inherits the clock dtype.
        env.st_argmin = EventRecorder(env.st_argmin)
    elif method == 'coupling':
        env = make_environment(env_config, config, seed)
    else:
        raise ValueError(f'Unknown evaluation method: {method}')

    # Reset before installing streams, matching training's initial-state setup.
    # Identical seeds share initial arrival draws across policies and methods.
    env.reset(seed=seed)
    env.env_state = env.env_state._replace(time=env.env_state.time.double())
    env.obs = Obs(env.env_state.queues, env.env_state.time)
    if method == 'coupling':
        install_streams(env, seed)
    action_generator = torch.Generator().manual_seed(seed)
    cumulative_cost = cumulative_time = 0.0
    records = []
    with torch.no_grad():
        for unit in range(1, number_of_unit + 1):
            unit_cost = unit_time = 0.0
            for offset in range(unit_length):
                queues = env.env_state.queues
                action = policy.act(queues, generator=action_generator, deterministic=False)
                if method == 'coupling':
                    info = paired_step(env, action)[-1]
                else:
                    # Same action shape and simulator step as ZO_eval's rollout.
                    info = env.step(action[0])[-1]
                dt, cost = float(info['event_time']), float(info['cost'])
                if not math.isfinite(dt) or dt < 0 or not math.isfinite(cost):
                    step = (unit - 1) * unit_length + offset + 1
                    raise RuntimeError(f'{checkpoint}, {method}, seed={seed}, step={step}: '
                                       f'invalid event duration/cost: {dt}, {cost}')
                unit_time += dt
                unit_cost += cost
            cumulative_time += unit_time
            cumulative_cost += unit_cost
            if unit_time <= 0:
                raise RuntimeError(f'{checkpoint}, {method}, seed={seed}, unit={unit}: '
                                   'average holding cost requires positive elapsed time')
            cumulative_average = cumulative_cost / cumulative_time
            unit_average = unit_cost / unit_time
            if not all(math.isfinite(value) for value in (
                    cumulative_time, cumulative_cost, cumulative_average, unit_average)):
                raise RuntimeError(f'{checkpoint}, {method}, seed={seed}, unit={unit}: '
                                   'nonfinite accumulated metrics')
            records.append((policy_index, checkpoint, method, seed, unit,
                            (unit - 1) * unit_length, unit * unit_length,
                            cumulative_time, unit_time, cumulative_cost, unit_cost,
                            cumulative_average, unit_average))
    return records


def positive_integer(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


def initialize_worker(payload):
    """Deserialize once per worker, including local simulator config functions."""
    global _worker_policy
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _worker_policy = cloudpickle.loads(payload)


def run_trajectory_job(job, policy, config, env_config):
    method, seed, _, checkpoint, _, _ = job
    print(f'Evaluating {checkpoint}: {method}, seed={seed}', flush=True)
    try:
        return evaluate_trajectory(policy, config, env_config, *job)
    finally:
        # Simulator reference cycles otherwise accumulate in long-lived workers.
        gc.collect()


def run_worker_job(job):
    return run_trajectory_job(job, *_worker_policy)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--policy_dir', type=Path, required=True,
                        help='Directory path, or a directory name under RL/PPO')
    parser.add_argument('--trajectory_number', type=positive_integer, required=True)
    parser.add_argument('--trajectory_unit_length', type=positive_integer, required=True,
                        help='Simulator events per unit')
    parser.add_argument('--number_of_unit', type=positive_integer, required=True)
    parser.add_argument('--indices', type=int, nargs='+', required=True,
                        help='Indices of original_XXXXXX.pt checkpoints')
    parser.add_argument('--random_seed', type=int, required=True,
                        help='First trajectory seed (shared across policies and methods)')
    parser.add_argument('--cpu', type=positive_integer, default=1,
                        help='Maximum trajectory workers (default: 1; capped by available CPUs)')
    args = parser.parse_args(argv)
    if not 0 <= args.random_seed <= args.random_seed + args.trajectory_number - 1 < 2**32:
        parser.error('All trajectory seeds must be in [0, 2**32 - 1]')
    if any(index < 0 or index > np.iinfo(np.int64).max for index in args.indices):
        parser.error('--indices must contain nonnegative int64 values')
    if len(set(args.indices)) != len(args.indices):
        parser.error('--indices must not contain duplicates')
    if args.trajectory_unit_length * args.number_of_unit > np.iinfo(np.int64).max:
        parser.error('Total trajectory length exceeds int64 range')
    if not args.policy_dir.is_dir() and not args.policy_dir.is_absolute():
        args.policy_dir = Path(__file__).resolve().parent / args.policy_dir
    args.policy_dir = args.policy_dir.resolve()
    missing = [str(args.policy_dir / f'original_{index:06d}.pt')
               for index in args.indices
               if not (args.policy_dir / f'original_{index:06d}.pt').is_file()]
    if missing:
        parser.error('Missing checkpoints: ' + ', '.join(missing))
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)
    workers = min(args.cpu, os.cpu_count() or 1, 2 * args.trajectory_number)
    print(f'Using {workers} trajectory worker(s)', flush=True)
    records = []
    for index in args.indices:
        path = args.policy_dir / f'original_{index:06d}.pt'
        policy, config, env_config = load_policy(path)
        jobs = [(method, seed, index, path.name,
                 args.trajectory_unit_length, args.number_of_unit)
                for method in ('baseline', 'coupling')
                for seed in range(args.random_seed, args.random_seed + args.trajectory_number)]
        if workers == 1:
            run = partial(run_trajectory_job, policy=policy, config=config, env_config=env_config)
            for result in map(run, jobs):
                records.extend(result)
        else:
            payload = cloudpickle.dumps((policy, config, env_config))
            with ProcessPoolExecutor(
                    max_workers=workers, mp_context=mp.get_context('spawn'),
                    initializer=initialize_worker, initargs=(payload,)) as pool:
                # map preserves policy/method/seed/unit ordering in both files.
                for result in pool.map(run_worker_job, jobs):
                    records.extend(result)
            del payload
        del policy, config, env_config
        gc.collect()

    data = np.array(records, dtype=RECORD_DTYPE)
    csv_path = args.policy_dir / 'couple_evaluation.csv'
    npy_path = args.policy_dir / 'couple_evaluation.npy'
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(RECORD_DTYPE.names)
        writer.writerows(data.tolist())
    np.save(npy_path, data, allow_pickle=False)
    print(f'Saved {len(data)} records to {csv_path} and {npy_path}', flush=True)


if __name__ == '__main__':
    main()
