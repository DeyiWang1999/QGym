"""Queue-only, time-weighted performance-difference comparison of ZO actors.

Example (from the repository root):
    python RL/PPO/pdl.py --policy_dir reentrant_7_split --indices 0 10 \
        --stationary_length 100000 --transient 10000 --sample_number 1000 \
        --random_seed 142 --max_coupled_steps 100000

Lengths count events, including transient events. Cached observations contain
only queue vectors and their occupation-time weights, never residual clocks or
service requirements. Each replicate draws fresh workloads and clocks, shared
by its two trajectories. Queue-only meeting (even before divergence) terminates
the replicate. In particular, this is the requested queue-only estimator, not
a guarantee of full-state coupling for non-memoryless service distributions.
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from RL.PPO.ZO_trainer import ZOPolicy, install_streams, make_environment, paired_step
from main.env import Obs, allocator


# Absolute simulation-time tolerance, independent of accumulated wall-clock time.
# Residual subtraction can leave a completed clock a few ulps below zero.
EVENT_TIME_TOLERANCE = 1e-12


def nonnegative_event_times(times, label):
    """Repair numerical negatives only; meaningful negative clocks still fail."""
    if (times < -EVENT_TIME_TOLERANCE).any():
        raise RuntimeError('Invalid {} event duration: {}'.format(label, float(times.min())))
    return times.clamp_min(0)


def atomic_json(path, report):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_policy(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config, env_config = checkpoint['config'], checkpoint['env_config']
    state = checkpoint['policy_state_dict']
    servers = state['network'].shape[0] // env_config['num_pool']
    policy = ZOPolicy(state['network'], config['model']['scale'], original_servers=servers)
    policy.load_state_dict(state, strict=True)
    policy.eval()
    return policy, config, env_config


def canonical(value):
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return value.tolist()
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(item) for item in value]
    return value


def sample_action(policy, queues, uniforms):
    cdf = policy.probabilities(queues).double().cumsum(-1)
    cdf[..., -1] = 1.0
    indices = (uniforms.unsqueeze(-1) >= cdf).sum(-1)
    return F.one_hot(indices, policy.q).float()


def reset_environment(config, env_config, queues, seed):
    env = make_environment(env_config, config, seed)
    env.reset(init_queues=queues, seed=seed)
    env.env_state = env.env_state._replace(time=env.env_state.time.double())
    env.obs = Obs(env.env_state.queues, env.env_state.time)
    install_streams(env, seed)
    return env


def candidate(env, action):
    """Plan the next event, repairing tiny negative residuals in simulator state.

    Repair the underlying residual as well as the candidate time so env.step
    sees the same zero-time event and never advances simulation time backwards.
    Only the queue's own component of each service vector is a live workload;
    other components can legitimately be negative in the existing simulator.
    """
    state = env.env_state
    if (state.arrival_times < 0).any():
        state = state._replace(arrival_times=nonnegative_event_times(state.arrival_times, 'arrival'))
        env.env_state = state
    action = torch.minimum(action * env.network, state.queues.unsqueeze(1).repeat(1, env.s, 1))
    work, _, counts = allocator(action, env.mu, state.service_times)
    service = []
    for q, count in enumerate(counts):
        if count:
            rates = torch.stack(work[q]).clamp(min=env.eps)
            durations = torch.stack(state.service_times[q][:count])[:, 0, q] / rates
            if (durations < 0).any():
                corrected = nonnegative_event_times(durations, 'service')
                for job in torch.nonzero(durations < 0, as_tuple=False).reshape(-1).tolist():
                    state.service_times[q][job][0, q] = 0.0
                durations = corrected
            service.append(durations.min())
        else:
            service.append(torch.tensor(env.inv_eps, dtype=torch.float64))
    times = torch.cat((state.arrival_times, torch.stack(service).reshape(1, -1)), dim=1).double()
    dt = float(times.min())
    if not math.isfinite(dt) or dt < 0:
        raise RuntimeError('Invalid candidate event duration: {}'.format(dt))
    return dt, work, counts


def advance(env, action, plan, dt):
    """Execute a due event, or consume work/time without creating an event."""
    duration, work, counts = plan
    state = env.env_state
    # Accumulate both sides in double precision, including the passive side.
    cost = float((state.queues.double() * env.h.double()).sum()) * dt
    if duration == dt:
        info = paired_step(env, action)[-1]
        if float(info['event_time']) != dt:
            raise RuntimeError('Candidate and simulator event durations disagree')
        return cost
    for q, count in enumerate(counts):
        if count:
            consumed = dt * torch.stack(work[q]).reshape(-1, 1, 1)
            state.service_times[q][:count] = list(
                (torch.stack(state.service_times[q][:count]) - consumed).unbind(0))
    env.env_state = state._replace(time=state.time + dt, arrival_times=state.arrival_times - dt)
    env.obs = Obs(env.env_state.queues, env.env_state.time)
    return cost


def collect_dataset(policy, config, env_config, args, metadata, cache, progress):
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            if json.loads(str(data['metadata'])) != metadata:
                raise ValueError('Cache metadata mismatch: {}'.format(cache))
            queues, weights = data['queues'].copy(), data['weights'].copy()
        progress('cache_loaded', args.stationary_length)
        return queues, weights
    initial = torch.tensor([env_config.get('init_queues', [0] * policy.q)]).float()
    env = reset_environment(config, env_config, initial, args.random_seed)
    generator = torch.Generator().manual_seed(args.random_seed)
    # Aggregate occupation time by queue vector; no hidden simulator state is saved.
    occupation = {}
    for step in range(args.stationary_length):
        queues = env.env_state.queues
        key = tuple(int(q) for q in queues.reshape(-1).tolist())
        uniforms = torch.rand((1, policy.s), generator=generator, dtype=torch.float64)
        action = sample_action(policy, queues, uniforms)
        plan = candidate(env, action)
        dt = plan[0]
        advance(env, action, plan, dt)
        if not math.isfinite(dt) or dt < 0:
            raise RuntimeError('Invalid stationary trajectory duration')
        if step >= args.transient and dt > 0:
            occupation[key] = occupation.get(key, 0.0) + dt
        if (step + 1) % 1000 == 0:
            progress('collecting', step + 1)
    if not occupation:
        raise RuntimeError('Post-transient trajectory has no positive occupation time')
    queues = np.asarray(list(occupation), dtype=np.int64)
    weights = np.asarray(list(occupation.values()), dtype=np.float64)
    temporary = cache.with_suffix('.tmp')
    with temporary.open('wb') as target:
        np.savez_compressed(target, queues=queues, weights=weights, metadata=json.dumps(metadata))
    temporary.replace(cache)
    progress('cache_created', args.stationary_length)
    return queues, weights


def replicate(baseline, comparison, config, env_config, queues, seed, limit):
    generator = torch.Generator().manual_seed(seed)
    uniforms = torch.rand((1, baseline.s), generator=generator, dtype=torch.float64)
    actions = [sample_action(policy, queues, uniforms) for policy in (baseline, comparison)]
    record = dict(seed=seed, initial_queues=queues.reshape(-1).tolist(),
                  first_actions=[a.argmax(-1).reshape(-1).tolist() for a in actions],
                  steps=0, elapsed_time=0.0, baseline_cost=0.0, comparison_cost=0.0,
                  cost_difference=0.0, status='same_action')
    if torch.equal(*actions):
        return record
    left = reset_environment(config, env_config, queues, seed)
    right = reset_environment(config, env_config, queues, seed)
    right.env_state = copy.deepcopy(left.env_state)
    right.obs = Obs(right.env_state.queues, right.env_state.time)
    difference = 0.0
    while limit is None or record['steps'] < limit:
        plans = [candidate(env, action) for env, action in zip((left, right), actions)]
        dt = min(plan[0] for plan in plans)
        costs = [advance(env, action, plan, dt)
                 for env, action, plan in zip((left, right), actions, plans)]
        difference += costs[1] - costs[0]
        record['steps'] += 1
        record['elapsed_time'] += dt
        record['baseline_cost'] += costs[0]
        record['comparison_cost'] += costs[1]
        if not all(math.isfinite(v) for v in (*costs, difference, record['elapsed_time'])):
            raise RuntimeError('Nonfinite paired trajectory cost/time')
        if torch.equal(left.env_state.queues, right.env_state.queues):
            record.update(status='met', cost_difference=difference)
            return record
        uniforms = torch.rand((1, comparison.s), generator=generator, dtype=torch.float64)
        actions = [sample_action(comparison, env.env_state.queues, uniforms) for env in (left, right)]
    record.update(status='incomplete', cost_difference=None, partial_cost_difference=difference)
    return record


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--policy_dir', type=Path, required=True)
    parser.add_argument('--indices', type=int, nargs=2, required=True, metavar=('BASELINE', 'COMPARISON'))
    parser.add_argument('--stationary_length', type=positive, required=True)
    parser.add_argument('--transient', type=int, required=True)
    parser.add_argument('--sample_number', type=positive, required=True)
    parser.add_argument('--random_seed', type=int, default=142)
    parser.add_argument('--max_coupled_steps', type=positive, default=None)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if not 0 <= args.transient < args.stationary_length:
        parser.error('Require 0 <= transient < stationary_length')
    if not 0 <= args.random_seed < 2**32:
        parser.error('random_seed must be uint32')
    if any(index < 0 for index in args.indices):
        parser.error('indices must be nonnegative')
    if not args.policy_dir.is_dir() and not args.policy_dir.is_absolute():
        args.policy_dir = Path(__file__).resolve().parent / args.policy_dir
    args.policy_dir = args.policy_dir.resolve()
    for index in args.indices:
        if not (args.policy_dir / 'original_{:06d}.pt'.format(index)).is_file():
            parser.error('Missing original_{:06d}.pt in {}'.format(index, args.policy_dir))
    return args


@torch.no_grad()
def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)
    paths = [args.policy_dir / 'original_{:06d}.pt'.format(i) for i in args.indices]
    baseline, config, env_config = load_policy(paths[0])
    comparison, other_config, other_env = load_policy(paths[1])
    if canonical(env_config) != canonical(other_env) or not torch.equal(baseline.network, comparison.network):
        raise ValueError('Policies must use the same environment and server network')
    if config['env']['env_temp'] != other_config['env']['env_temp']:
        raise ValueError('Policies have different simulator temperatures')
    if env_config['lam_type'] not in ('constant', 'hyper'):
        raise ValueError('Stationary sampling requires time-independent arrival rates')
    hashes = [fingerprint(path) for path in paths]
    metadata = dict(version=1, baseline_sha256=hashes[0], stationary_length=args.stationary_length,
                    transient=args.transient, seed=args.random_seed, sampling='occupation_time')
    cache_key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:16]
    cache = args.policy_dir / 'pdl_stationary_{}_{:06d}.npz'.format(cache_key, args.indices[0])
    output = args.output or args.policy_dir / 'pdl_{:06d}_{:06d}_seed_{}.json'.format(*args.indices, args.random_seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(parameters={key: str(value) if isinstance(value, Path) else value
                              for key, value in vars(args).items()},
                  checkpoints=[dict(path=str(p), sha256=h) for p, h in zip(paths, hashes)],
                  cache=str(cache), cache_metadata=metadata, status='collecting',
                  records=[], completed_samples=0, incomplete_samples=0, running_sum=0.0,
                  verdict=None, initialization='fresh shared clocks and service requirements',
                  stopping_rule='first queue equality after a shared event, including before divergence')
    def progress(status, steps):
        report.update(dataset_status=status, stationary_steps=steps)
        atomic_json(output, report)
        print('Stationary dataset: {} ({}/{})'.format(status, steps, args.stationary_length), flush=True)
    atomic_json(output, report)
    try:
        queues, weights = collect_dataset(baseline, config, env_config, args, metadata, cache, progress)
        if (queues.ndim != 2 or queues.shape[1] != baseline.q or weights.shape != (len(queues),)
                or not np.isfinite(weights).all() or not (weights > 0).all()
                or not np.isfinite(queues).all() or not (queues >= 0).all()):
            raise ValueError('Invalid stationary dataset')
        cumulative = np.cumsum(weights / weights.sum())
        cumulative[-1] = 1.0
        rng = np.random.default_rng(np.random.SeedSequence([args.random_seed, 1]))
        report.update(status='sampling', dataset_states=len(queues), dataset_total_time=float(weights.sum()))
        atomic_json(output, report)
        for index in range(args.sample_number):
            row = int(np.searchsorted(cumulative, rng.random(), side='right'))
            seed = int(np.random.SeedSequence([args.random_seed, 2, index]).generate_state(1)[0])
            record = replicate(baseline, comparison, config, env_config,
                               torch.tensor(queues[row:row + 1]).float(), seed, args.max_coupled_steps)
            record.update(sample_index=index, dataset_row=row)
            report['records'].append(record)
            if record['status'] == 'incomplete':
                report['incomplete_samples'] += 1
            else:
                report['completed_samples'] += 1
                report['running_sum'] = math.fsum(r['cost_difference'] for r in report['records']
                                                 if r['cost_difference'] is not None)
            atomic_json(output, report)
            print('Sample {}/{}: {}, sum={}'.format(index + 1, args.sample_number,
                                                    record['status'], report['running_sum']), flush=True)
        report['status'] = 'incomplete' if report['incomplete_samples'] else 'complete'
        if not report['incomplete_samples']:
            total = report['running_sum']
            report['verdict'] = 'baseline_better' if total > 0 else 'comparison_better' if total < 0 else 'cannot_tell'
        atomic_json(output, report)
    except (Exception, KeyboardInterrupt) as error:
        report.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'error', error=str(error))
        atomic_json(output, report)
        raise
    print('Saved {}: {}'.format(output, report['verdict'] or 'verdict withheld'), flush=True)


if __name__ == '__main__':
    main()
