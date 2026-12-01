"""Actor-only ZO training with group-coupled standby-queue renewal sampling.

Actions are reselected at every shared event boundary. Standby reordering and
these extra decision epochs intentionally change the training service discipline.
"""
import copy
import json
import math
import multiprocessing as mp
import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from RL.utils.rl_env import load_rl_p_env
from main.env import EnvState, Obs


PRETRAIN_EVALUATION_PATH = Path(__file__).resolve().parent / 'pretrain_evaluation.json'


def log_progress(message):
    """Print local wall-clock time, including UTC offset, without buffering."""
    timestamp = datetime.now().astimezone().isoformat(sep=' ', timespec='seconds')
    print(f'[{timestamp}] {message}', flush=True)


class ZOPolicy(nn.Module):
    """WC PPO's Tanh actor architecture and orthogonal initialization, no critic."""

    def __init__(self, network, scale=10, randomize=False, original_servers=None):
        super().__init__()
        self.register_buffer('network', torch.as_tensor(network).float())
        self.s, self.q = self.network.shape
        if not (self.network.sum(-1) > 0).all():
            raise ValueError('Each server must have at least one compatible queue')
        self.randomize = randomize
        self.register_buffer('mean_queue_length', torch.tensor(0.))
        self.register_buffer('std_queue_length', torch.tensor(1.))
        servers = original_servers or self.s
        widths = [self.q, scale * self.q,
                  scale * int(math.sqrt(self.q * servers)), scale * servers]
        layers = []
        for left, right in zip(widths, widths[1:]):
            layer = nn.Linear(left, right)
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            nn.init.zeros_(layer.bias)
            layers.extend([layer, nn.Tanh()])
        self.policy_net = nn.Sequential(*layers)
        self.action_net = nn.Linear(widths[-1], self.s * self.q)
        nn.init.orthogonal_(self.action_net.weight, gain=0.01)
        nn.init.zeros_(self.action_net.bias)

    def update_mean_std(self, mean_queue_length, std_queue_length):
        self.mean_queue_length.copy_(torch.as_tensor(mean_queue_length))
        self.std_queue_length.copy_(torch.as_tensor(std_queue_length))

    def standardize_queues(self, queues):
        return ((queues - self.mean_queue_length) / (self.std_queue_length + 1e-8)).float()

    def probabilities(self, queues):
        queues = queues.float().reshape(-1, self.q)
        logits = self.action_net(self.policy_net(self.standardize_queues(queues))).reshape(-1, self.s, self.q)
        # Mask logits before softmax to avoid underflow leaving a busy server idle.
        allowed = (self.network > 0).unsqueeze(0) & (queues > 0).unsqueeze(1)
        allowed = torch.where(allowed.any(-1, keepdim=True), allowed,
                              (self.network > 0).unsqueeze(0))
        return logits.masked_fill(~allowed, -torch.inf).softmax(-1)

    def act(self, queues, generator=None, *, deterministic=None):
        probs = self.probabilities(queues)
        if deterministic is False or (deterministic is None and self.randomize):
            indices = torch.multinomial(probs.reshape(-1, self.q), 1,
                                        generator=generator).reshape(-1, self.s)
        else:
            indices = probs.argmax(-1)
        return F.one_hot(indices, self.q).float()


class EventRecorder(nn.Module):
    """Record the actual event index, including routed service completions."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.index = 0

    def forward(self, times):
        self.index = int(times.argmin())
        # ZO evaluation needs an exact event, not a differentiable surrogate.
        # The base softmax surrogate produces NaNs for infinite disabled clocks.
        return F.one_hot(torch.tensor(self.index, device=times.device),
                         num_classes=times.shape[-1]).float()


def make_environment(env_config, config, seed):
    env = load_rl_p_env(copy.deepcopy(env_config), config['env']['env_temp'],
                        1, seed, 'WC', torch.device('cpu'))
    # Rounding the minimum clock to float32 can advance beyond another event
    # and leave a negative residual clock for the next step.
    env.event_time_dtype = torch.float64
    # PPO expands the actor's server rows; expand simulator rows consistently.
    pool = env_config['num_pool']
    env.network = env.network.repeat_interleave(pool, dim=1)
    # A float64 scalar times a float32 rate vector still produces float32 in
    # Torch. Keep rates double too, so consumed service work is not rounded up.
    env.mu = env.mu.repeat_interleave(pool, dim=1).double()
    env.s = env.network.shape[1]
    return env


def install_streams(env, seed):
    """Install instance-local, destination-indexed renewal sampling streams.

    Original sampler functions retain the configured marginal distributions.
    Each queue's stream advances only for its own external arrivals or entering
    jobs; discarded vector components never advance another queue's stream.
    """
    env.st_argmin = EventRecorder(env.st_argmin)
    # Empty queues must never generate the base simulator's finite dummy event.
    env.inv_eps = float('inf')
    streams = {
        (kind, q): np.random.RandomState(
            np.random.SeedSequence([seed, kind, q]).generate_state(1)[0])
        for kind in range(2) for q in range(env.q)
    }
    original_arrivals = env.draw_inter_arrivals_core
    original_service = env.draw_service_core

    def draw(original, kind, q, instance, time):
        previous = instance.state
        instance.state = streams[kind, q]
        try:
            return original(instance, time)
        finally:
            instance.state = previous

    def arrivals(instance, time):
        result = torch.zeros((1, instance.q), dtype=torch.float64)
        event = instance.st_argmin.index
        if event < instance.q:
            result[0, event] = draw(original_arrivals, 0, event, instance, time)[0, event]
        instance.zo_last_interarrivals = result
        return result

    def service(instance, time):
        delta = instance.queue_event_options[instance.st_argmin.index]
        destinations = torch.nonzero(delta == 1).flatten()
        if len(destinations) != 1:
            raise ValueError('Renewal evaluation requires one destination per arriving job')
        q = int(destinations[0])
        return draw(original_service, 1, q, instance, time)

    env.draw_inter_arrivals_core = arrivals
    env.draw_service_core = service
    time = torch.zeros((1, 1), dtype=torch.float64)
    clocks = torch.full((1, env.q), torch.inf, dtype=torch.float64)
    for q in range(env.q):
        if torch.count_nonzero(env.queue_event_options[q]):
            clocks[0, q] = draw(original_arrivals, 0, q, env, time)[0, q]
    queues = torch.zeros((1, env.q))
    env.env_state = EnvState(queues, time, [[] for _ in range(env.q)], clocks)
    env.obs = Obs(queues, time)
    if not torch.isfinite(clocks).any():
        raise ValueError('An empty-to-empty cycle requires an active external arrival')


def paired_step(env, action):
    """Advance the unchanged simulator, then restore external-only clocks."""
    previous_clocks = env.env_state.arrival_times.clone()
    env.zo_last_interarrivals = None
    result = env.step(action)
    dt = result[-1]['event_time']
    clocks = previous_clocks - dt
    event = env.st_argmin.index
    if event < env.q:
        if env.zo_last_interarrivals is None:
            raise ValueError('External arrival event did not add a job')
        clocks[0, event] += env.zo_last_interarrivals[0, event]
    env.env_state = env.env_state._replace(arrival_times=clocks)
    result[-1]['state'] = env.env_state
    return result


def coupled_action(policy, queues, generator):
    """One shared uniform per event/server, even for idle or forced choices."""
    probs = policy.probabilities(queues)
    uniforms = torch.rand(probs.shape[:-1] + (1,), generator=generator,
                          dtype=torch.float64)
    cdf = probs.double().cumsum(-1)
    cdf = cdf / cdf[..., -1:]
    indices = (uniforms >= cdf).sum(-1).clamp_max(policy.q - 1)
    return F.one_hot(indices, policy.q).float()


def pack_state(state):
    """Copy CPU state into NumPy arrays, avoiding per-job Torch IPC handles."""
    def array(tensor):
        return tensor.detach().cpu().numpy().copy()

    return (array(state.queues), array(state.time),
            [array(torch.stack(queue)) if queue else None
             for queue in state.service_times], array(state.arrival_times))


def unpack_state(packed):
    """Restore every residual clock and queued service job without resampling."""
    queues, time, services, arrivals = packed
    return EnvState(torch.from_numpy(queues.copy()), torch.from_numpy(time.copy()),
                    [list(torch.from_numpy(queue.copy()).unbind(0))
                     if queue is not None else [] for queue in services],
                    torch.from_numpy(arrivals.copy()))


def evaluate_packed_trajectory(job):
    """Only baseline evaluations return state across the process boundary."""
    env_config, config, policy, packed, seed, keep_state = job[:6]
    if len(job) > 6:
        score, state, samples, cost, elapsed, steps = evaluate_trajectory(
            (env_config, config, policy, unpack_state(packed), seed),
            return_state=keep_state, sample_count=job[6], sample_seed=job[7])
        return score, pack_state(state) if keep_state else None, samples, cost, elapsed, steps
    score, state, cost, elapsed, steps = evaluate_trajectory(
        (env_config, config, policy, unpack_state(packed), seed),
        return_state=keep_state)
    return score, pack_state(state) if keep_state else None, cost, elapsed, steps


def renewal_step_cap(config):
    cap = config['training'].get('renewal_max_steps', 100000)
    if type(cap) is not int or cap <= 0:
        raise ValueError('training.renewal_max_steps must be a positive integer')
    return cap


def evaluate_trajectory(job, *, return_state=True, sample_count=None, sample_seed=0):
    """Sample until first return to empty or the configured event cap.

    Capped cycles contribute their observed cost and elapsed time, without
    extrapolation or continuation into the next independently seeded cycle.
    """
    env_config, config, policy, initial_state, seed = job
    max_steps = renewal_step_cap(config)
    torch.set_num_threads(1)
    env = make_environment(env_config, config, seed)
    # Every evaluation starts empty; no residual state carries across cycles.
    install_streams(env, seed)
    integral = elapsed = 0.0
    policy.eval()
    action_generator = torch.Generator().manual_seed(seed)
    # Independent reservoir slots give uniform event-state draws WITH replacement,
    # without retaining the trajectory or consuming any training/action RNG draws.
    sample_rng = np.random.default_rng(sample_seed)
    samples = np.empty((sample_count or 0, policy.q), dtype=np.float32)
    seen = 0
    with torch.no_grad():
        step = 0
        has_been_nonempty = False
        while step < max_steps:
            queues = env.env_state.queues.clone()
            if sample_count:
                seen += 1
                replace = sample_rng.integers(seen, size=sample_count) == 0
                samples[replace] = queues.numpy().reshape(-1)
            _, _, _, _, info = paired_step(
                env, coupled_action(policy, queues, action_generator))
            dt = float(info['event_time'])
            if not math.isfinite(dt) or dt < 0:
                raise RuntimeError(
                    f'Invalid event duration: dt={dt!r}, seed={seed}, '
                    f'step={step + 1}, event={env.st_argmin.index}, '
                    f'time={env.env_state.time.tolist()}')
            integral += float(info['cost'])
            elapsed += dt
            step += 1
            nonempty = bool(torch.any(env.env_state.queues > 0))
            has_been_nonempty = has_been_nonempty or nonempty
            if has_been_nonempty and not nonempty:
                break
    if elapsed <= 0:
        raise RuntimeError('Evaluation must have positive elapsed time')
    result = integral / elapsed, copy.deepcopy(env.env_state) if return_state else None
    return (*result, samples, integral, elapsed, step) if sample_count is not None else (*result, integral, elapsed, step)


class CompensatedSum:
    """Neumaier summation retains small increments alongside large totals."""

    def __init__(self):
        self.total = self.correction = 0.0

    def add(self, value):
        value = float(value)
        updated = self.total + value
        if abs(self.total) >= abs(value):
            self.correction += (self.total - updated) + value
        else:
            self.correction += (value - updated) + self.total
        self.total = updated
        result = self.total + self.correction
        if not math.isfinite(result):
            raise RuntimeError('Nonfinite accumulated time or cost')
        return result


def subtract_residual(remaining, consumed):
    """Clamp only roundoff-sized negatives; never hide an overshot event."""
    if remaining == math.inf:
        return remaining
    residual = float(remaining) - float(consumed)
    tolerance = 16 * np.finfo(np.float64).eps * max(abs(remaining), abs(consumed))
    if not math.isfinite(residual) or residual < -tolerance:
        raise RuntimeError(f'Invalid residual: remaining={remaining}, consumed={consumed}')
    return max(0.0, residual)


class StrongRenewalTrajectory:
    """Single-server-per-queue state with deferred ordinary-head load draws."""

    def __init__(self, env_config, config, seed):
        self.env = make_environment(env_config, config, seed)
        env = self.env
        if torch.any((env.network[0] > 0).sum(0) > 1):
            raise ValueError('Strong renewal requires at most one server per queue, including pool copies')
        self.q = env.q
        self.ordinary = [deque() for _ in range(self.q)]
        self.standby = [deque() for _ in range(self.q)]
        self.time = self.cost = 0.0
        self.cost_sum = CompensatedSum()
        self.steps = self.shared_steps = 0
        self.has_been_nonempty = self.done = self.completed = False
        self.max_steps = renewal_step_cap(config)
        self.arrival_rngs = [np.random.RandomState(
            np.random.SeedSequence([seed, 0, q]).generate_state(1)[0])
            for q in range(self.q)]
        self.arrivals = np.full(self.q, np.inf, dtype=np.float64)
        self.delta = env.queue_event_options.detach().cpu().numpy()
        for q in range(self.q):
            if np.any(self.delta[q]):
                expected = np.eye(self.q)[q]
                if not np.array_equal(self.delta[q], expected):
                    raise ValueError('External arrival must add one job to its own queue')
                self.arrivals[q] = self.draw_arrival(q)
            service_delta = self.delta[self.q + q]
            destinations = np.flatnonzero(service_delta == 1)
            if (service_delta[q] != -1 or len(destinations) > 1
                    or np.count_nonzero(service_delta) != 1 + len(destinations)):
                raise ValueError('Service completion must remove one job and route to at most one queue')
        if not np.isfinite(self.arrivals).any():
            raise ValueError('An empty-to-empty cycle requires an active external arrival')
        self.mu = env.mu[0].numpy()
        self.network = env.network[0].numpy()
        self.h = env.h.numpy()

    def draw(self, sampler, rng, q):
        previous = self.env.state
        self.env.state = rng
        try:
            value = float(sampler(self.env, torch.tensor([[self.time]], dtype=torch.float64))[0, q])
        finally:
            self.env.state = previous
        if not math.isfinite(value) or value < 0:
            raise RuntimeError(f'Invalid sampled duration/load for queue {q}: {value}')
        return value

    def draw_arrival(self, q):
        return self.draw(self.env.draw_inter_arrivals_core, self.arrival_rngs[q], q)

    def queues(self):
        return np.array([len(a) + len(b) for a, b in zip(self.ordinary, self.standby)],
                        dtype=np.float32)

    def needs_load(self, q):
        return bool(self.ordinary[q]) and self.ordinary[q][0] is None

    def head_queue(self, q):
        return self.ordinary[q] if self.ordinary[q] else self.standby[q]

    def next_event(self, action):
        rates = (action[0].numpy() * self.network * self.mu).sum(0)
        service = np.full(self.q, np.inf, dtype=np.float64)
        for q, rate in enumerate(rates):
            queue = self.head_queue(q)
            if queue and rate > 0:
                if queue[0] is None:
                    raise RuntimeError('An ordinary head was not assigned a load')
                service[q] = queue[0] / rate
        clocks = np.concatenate((self.arrivals, service))
        event = int(clocks.argmin())
        return float(clocks[event]), event, rates

    def advance(self, dt, event, rates, fires, shared_time):
        """Advance service work; arrival clocks and elapsed time belong to the group."""
        self.cost = self.cost_sum.add(dt * float(np.dot(self.queues().astype(np.float64), self.h)))
        self.time = shared_time
        self.shared_steps += 1
        for q, rate in enumerate(rates):
            queue = self.head_queue(q)
            if queue and rate > 0:
                queue[0] = subtract_residual(queue[0], dt * rate)
        if not fires:
            return
        self.steps += 1
        if event < self.q:
            self.ordinary[event].append(None)
        else:
            q = event - self.q
            self.head_queue(q).popleft()
            for destination in np.flatnonzero(self.delta[event] == 1):
                # Standby completions always route into the ordinary queue.
                self.ordinary[int(destination)].append(None)
        nonempty = any(self.ordinary) or any(self.standby)
        self.has_been_nonempty |= nonempty
        self.completed = self.has_been_nonempty and not nonempty
        self.done = self.completed or self.steps >= self.max_steps


def couple_head_loads(paths, service_rngs):
    """One fresh draw per queue needing service, with optional head displacement."""
    active = [path for path in paths if not path.done]
    moved = 0
    if not active:
        return moved
    for q in range(active[0].q):
        needs = [path.needs_load(q) for path in active]
        if not any(needs):
            continue
        # Decide from the pre-displacement heads, then move each eligible head
        # once. The operation is symmetric across original and perturbed paths.
        for other, needs_load in zip(active, needs):
            if not needs_load and len(other.ordinary[q]) > 1:
                other.standby[q].append(other.ordinary[q].popleft())
                moved += 1
        sampler_path = active[needs.index(True)]
        load = sampler_path.draw(sampler_path.env.draw_service_core, service_rngs[q], q)
        for path in active:
            if path.needs_load(q):
                path.ordinary[q][0] = load
    return moved


def evaluate_group(job):
    """Simulate one path per policy on a single shared relative-event clock."""
    env_config, config, policies, seed, sample_count, sample_seed = job
    torch.set_num_threads(1)
    if not policies:
        raise ValueError('A coupled group must contain at least one policy')
    paths = [StrongRenewalTrajectory(env_config, config, seed) for _ in policies]
    service_rngs = [np.random.RandomState(
        np.random.SeedSequence([seed, 1, q]).generate_state(1)[0])
        for q in range(paths[0].q)]
    # Identical generators preserve the existing inverse-CDF action coupling.
    generators = [torch.Generator().manual_seed(seed) for _ in policies]
    sample_rng = np.random.default_rng(sample_seed)
    samples = np.empty((sample_count, policies[0].q), dtype=np.float32)
    seen = shared_steps = standby_moves = 0
    clock = CompensatedSum()
    # One external clock vector and one queue-indexed arrival stream per group.
    # Sharing the vector prevents independent subtraction/reset rounding from
    # desynchronizing mathematically identical external arrival events.
    arrivals = paths[0].arrivals.copy()
    for path in paths:
        if not np.array_equal(path.arrivals, arrivals):
            raise RuntimeError('Initial coupled arrival clocks differ')
        path.arrivals = arrivals
    for policy in policies:
        policy.eval()
    with torch.no_grad():
        while not all(path.done for path in paths):
            standby_moves += couple_head_loads(paths, service_rngs)
            events = []
            for path, policy, generator in zip(paths, policies, generators):
                if path.done:
                    events.append((np.inf, None, None))
                else:
                    queues = torch.from_numpy(path.queues()).reshape(1, -1)
                    events.append(path.next_event(coupled_action(policy, queues, generator)))
            dt = min(event[0] for event in events)
            if not math.isfinite(dt) or dt < 0:
                raise RuntimeError(f'Invalid group event duration: {dt}, seed={seed}')
            # Preserve uniform sampling over baseline's actual pre-event states.
            if sample_count and not paths[0].done and events[0][0] == dt:
                seen += 1
                replace = sample_rng.integers(seen, size=sample_count) == 0
                samples[replace] = paths[0].queues()
            shared_time = clock.add(dt)
            active = [path for path in paths if not path.done]
            # Exact comparison of relative durations: never merge distinct nearby
            # events with isclose(), nor subtract large absolute timestamps.
            due_arrivals = {event for duration, event, _ in events
                            if duration == dt and event < paths[0].q}
            for q in range(len(arrivals)):
                arrivals[q] = subtract_residual(arrivals[q], dt)
            for path, (duration, event, rates) in zip(paths, events):
                if not path.done:
                    path.advance(dt, event, rates, duration == dt, shared_time)
            # All active paths share external arrivals. Always use the same RNG
            # owner, even after its own renewal finishes, with the group time.
            arrival_owner = paths[0]
            saved_time = arrival_owner.time
            arrival_owner.time = shared_time
            try:
                for q in due_arrivals:
                    arrivals[q] = arrival_owner.draw_arrival(q)
            finally:
                arrival_owner.time = saved_time
            if any(path.time != shared_time for path in active):
                raise RuntimeError('Coupled trajectory clocks diverged')
            shared_steps += 1
    trajectories = []
    for path in paths:
        if path.time <= 0:
            raise RuntimeError('Evaluation must have positive elapsed time')
        trajectories.append(dict(cost=path.cost, elapsed=path.time, steps=path.steps,
                                 shared_steps=path.shared_steps, completed=path.completed))
    return dict(trajectories=trajectories, samples=samples,
                shared_steps=shared_steps, standby_moves=standby_moves)


def policy_diagnostics(policies, queues, partitions):
    """Compare masked distributions using full queue vectors as actor inputs."""
    original = policies[0]
    available = ((queues > 0).unsqueeze(1) & (original.network > 0).unsqueeze(0)).sum(-1)
    choice = available > 1
    total = available.numel()
    with torch.no_grad():
        baseline = original.probabilities(queues)
        comparisons = []
        for partition, policy in zip(partitions, policies[1:]):
            tv = (policy.probabilities(queues) - baseline).abs().sum(-1) / 2
            eligible = tv[choice]
            mean = float(eligible.mean()) if eligible.numel() else None
            comparisons.append(dict(
                partition=partition, mean_total_variation=mean,
                max_total_variation=float(eligible.max()) if eligible.numel() else None,
                similarity=1 - mean if mean is not None else None,
                mean_total_variation_with_choice=mean,
                per_server_mean_total_variation=[
                    float(tv[:, s][choice[:, s]].mean()) if choice[:, s].any() else None
                    for s in range(original.s)]))
    return dict(sampled_states=len(queues), servers=original.s,
                similarity_per_server_states=int(choice.sum()),
                per_server_states=total, at_most_one_nonempty=int((available <= 1).sum()),
                at_most_one_nonempty_fraction=float((available <= 1).float().mean()),
                zero_nonempty=int((available == 0).sum()),
                one_nonempty=int((available == 1).sum()), comparisons=comparisons)


def evaluate_pretrain_trajectory(job):
    """PPO WC pre-training evaluation: reset, test_T events, base simulator."""
    env_config, config, policy, seed = job
    torch.set_num_threads(1)
    env = load_rl_p_env(copy.deepcopy(env_config), config['env']['env_temp'],
                        1, seed, 'WC', torch.device('cpu'))
    obs, state = env.reset(seed=env.seed)
    queue_integrals = torch.tensor([[0.]])
    action_generator = torch.Generator().manual_seed(seed)
    policy.eval()
    with torch.no_grad():
        for _ in range(env_config['test_T']):
            queues = torch.as_tensor(obs[0]).reshape(env.batch, -1)
            action = policy.act(queues, generator=action_generator, deterministic=False)
            _, _, _, _, info = env.step(action[0])
            obs, state = info['obs'], info['state']
            queue_integrals = queue_integrals + info['queues'] * info['event_time']
    means = queue_integrals / state.time
    if not torch.isfinite(means).all():
        raise RuntimeError(f'Nonfinite pre-training evaluation for seed {seed}')
    return means.numpy()


def perturbation_ratio(training, iteration):
    start, end = training['initial_perturbation_ratio'], training['ending_perturbation_ratio']
    fraction = iteration / max(training['total_iterations'] - 1, 1)
    scheduler = training['perturbation_scheduler']
    if scheduler == 'logarithmic':
        # Constant slope in log(distance), with exact configured endpoints.
        return math.exp(math.log(start) + fraction * (math.log(end) - math.log(start)))
    if scheduler == 'linear':
        return start + fraction * (end - start)
    if scheduler == 'cosine':
        return end + (start - end) * (1 + math.cos(math.pi * fraction)) / 2
    raise ValueError(f'Unknown perturbation scheduler: {scheduler}')


def parameter_partitions(policy, mode, count):
    sizes = [p.numel() for p in policy.parameters()]
    total = sum(sizes)
    if mode == 'vanilla':
        return [slice(0, total)]
    if mode == 'partitioned':
        if not isinstance(count, int) or not 1 <= count <= total:
            raise ValueError(f'partition_count must be an integer between 1 and {total}')
        sizes = [total // count] * count
        sizes[-1] += total % count
    elif mode not in ('split_layer', 'split_vanilla'):
        raise ValueError(f'Unknown training mode: {mode}')
    offset, partitions = 0, []
    for size in sizes:
        partitions.append(slice(offset, offset + size))
        offset += size
    return partitions


class ZerothOrderTrainer:
    def __init__(self, env_config, config, output_dir):
        self.env_config, self.config = copy.deepcopy(env_config), copy.deepcopy(config)
        self.training = config['training']
        self.pretrain_evaluation_enabled = config.get('pretrain_evaluation', {}).get('enabled', True)
        if not isinstance(self.pretrain_evaluation_enabled, bool):
            raise ValueError('pretrain_evaluation.enabled must be true or false')
        t = self.training
        self.renewal_cycles = t.get('renewal_cycles', 1)
        if type(self.renewal_cycles) is not int or self.renewal_cycles <= 0:
            raise ValueError('training.renewal_cycles must be a positive integer')
        self.renewal_max_steps = renewal_step_cap(config)
        diagnostics = t.get('policy_diagnostics', {})
        if not isinstance(diagnostics.get('enabled', False), bool):
            raise ValueError('policy_diagnostics.enabled must be true or false')
        self.diagnostics_enabled = diagnostics.get('enabled', False)
        self.diagnostic_samples = diagnostics.get('num_samples', 1000)
        if self.diagnostics_enabled and (type(self.diagnostic_samples) is not int or self.diagnostic_samples <= 0):
            raise ValueError('policy_diagnostics.num_samples must be a positive integer')
        for key in ('total_iterations', 'max_cpus'):
            if not isinstance(t[key], int) or t[key] <= 0:
                raise ValueError(f'{key} must be a positive integer')
        if not (0 < t['ending_perturbation_ratio'] <= t['initial_perturbation_ratio']
                and math.isfinite(t['initial_perturbation_ratio'])):
            raise ValueError('Require finite 0 < ending_perturbation_ratio <= initial_perturbation_ratio')
        if not math.isfinite(t['update_ratio']) or t['update_ratio'] < 0:
            raise ValueError('update_ratio must be finite and nonnegative')
        perturbation_ratio(t, 0)
        bc = config['behavior_cloning']
        if not isinstance(bc.get('enabled', True), bool):
            raise ValueError('behavior_cloning.enabled must be true or false')
        if bc.get('enabled', True):
            for key in ('epochs', 'num_samples', 'batch_size'):
                if not isinstance(bc[key], int) or bc[key] <= 0:
                    raise ValueError(f'behavior_cloning.{key} must be a positive integer')
            if not math.isfinite(bc['learning_rate']) or bc['learning_rate'] <= 0:
                raise ValueError('behavior_cloning.learning_rate must be positive and finite')
        if config['env']['device'] != 'cpu':
            raise ValueError('ZO evaluation supports CPU only')
        torch.set_num_threads(1)
        torch.manual_seed(config['env']['model_seed'])
        np.random.seed(config['env']['model_seed'])
        env = make_environment(env_config, config, config['env']['train_seed'])
        if torch.any((env.network[0] > 0).sum(0) > 1):
            raise ValueError('Strong renewal requires at most one server per queue, including pool copies')
        self.policy = ZOPolicy(env.network[0], config['model']['scale'], config['env']['randomize'],
                               env.s // env_config['num_pool'])
        self.service_rates = env.mu[0].float().clone()
        self.partitions = parameter_partitions(self.policy, t['mode'], t['partition_count'])
        self.generator = torch.Generator().manual_seed(t['perturbation_seed'])
        self.reset_evaluation_cycles(0)
        self.workers = min(48, t['max_cpus'], os.cpu_count() or 1,
                           len(self.seeds))
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)

    def reset_evaluation_cycles(self, iteration):
        """Independent cycle seeds, each shared by the full policy group."""
        self.seeds, self.states = [], []
        for cycle in range(self.renewal_cycles):
            # Preserve the original one-cycle seed sequence for cycle zero.
            key = [self.config['env']['train_seed'], iteration]
            if cycle:
                key.append(cycle)
            seed = int(np.random.SeedSequence(key).generate_state(1)[0])
            env = make_environment(self.env_config, self.config, seed)
            install_streams(env, seed)
            self.seeds.append(seed)
            self.states.append(copy.deepcopy(env.env_state))

    def pretrain(self):
        """Uniform integer queues 0..100, queue-length x service-rate teacher, MSE/Adam."""
        bc = self.config['behavior_cloning']
        if not bc.get('enabled', True):
            self.policy.eval()
            torch.save(self.policy.state_dict(), self.output_dir / 'initial_policy.pt')
            log_progress(f'Behavioral cloning disabled; initial policy saved to {self.output_dir / "initial_policy.pt"}')
            return
        log_progress('Behavioral cloning started')
        optimizer = torch.optim.Adam(self.policy.parameters(), lr=bc['learning_rate'])
        self.policy.train()
        for _ in range(bc['epochs']):
            for offset in range(0, bc['num_samples'], bc['batch_size']):
                size = min(bc['batch_size'], bc['num_samples'] - offset)
                queues = torch.tensor(np.random.randint(0, 101, (size, self.policy.q))).float()
                compatible = (self.policy.network > 0).unsqueeze(0)
                target = queues.unsqueeze(1) * self.service_rates.unsqueeze(0) * compatible
                # Zero-score rows fall back to nonempty compatible queues, or
                # all compatible queues when idle, matching the actor's mask.
                fallback = compatible & (queues > 0).unsqueeze(1)
                fallback = torch.where(fallback.any(-1, keepdim=True), fallback, compatible)
                target = torch.where(target.sum(-1, keepdim=True) > 0, target, fallback.float())
                target = target / target.sum(-1, keepdim=True)
                optimizer.zero_grad()
                loss = F.mse_loss(self.policy.probabilities(queues), target)
                loss.backward()
                optimizer.step()
        self.policy.eval()
        torch.save(self.policy.state_dict(), self.output_dir / 'initial_policy.pt')
        log_progress(f'Behavioral cloning finished; initial policy saved to {self.output_dir / "initial_policy.pt"}')

    def train(self):
        self.pretrain()
        self.pre_train_eval()
        initial_parameters = parameters_to_vector(self.policy.parameters()).detach()
        para_maxima = [float(initial_parameters[part].abs().max()) for part in self.partitions]
        # Fix scales after behavioral cloning. Zero parts inherit the preceding
        # part's initial scale, including through consecutive zero parts.
        # Leading zero parts have no preceding scale and remain unchanged.
        perturbation_scales = []
        previous_scale = 0.0
        for maximum in para_maxima:
            previous_scale = maximum if maximum != 0 else previous_scale
            perturbation_scales.append(previous_scale)
        active_partitions = [i for i, scale in enumerate(perturbation_scales) if scale != 0]
        split_vanilla = self.training['mode'] == 'split_vanilla'
        workers = min(self.workers, len(self.seeds))
        pool = ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) if workers > 1 else None
        cumulative_sampled_steps = 0
        try:
            for iteration in range(self.training['total_iterations']):
                label = f"Training iteration {iteration + 1}/{self.training['total_iterations']}"
                log_progress(f'{label} in progress')
                self.reset_evaluation_cycles(iteration)
                ratio = perturbation_ratio(self.training, iteration)
                base = parameters_to_vector(self.policy.parameters()).detach().clone()
                torch.save({'iteration': iteration, 'policy_state_dict': self.policy.state_dict(),
                            'config': self.config, 'env_config': self.env_config,
                            'initial_states': self.states, 'evaluation_seeds': self.seeds},
                           self.output_dir / f'original_{iteration:06d}.pt')
                policies, directions = [copy.deepcopy(self.policy)], []
                distances = [ratio * scale for scale in perturbation_scales]
                candidate = base.clone()
                for index in active_partitions:
                    part = self.partitions[index]
                    distance = distances[index]
                    direction = torch.randint(0, 2, (part.stop - part.start,), generator=self.generator).float() * 2 - 1
                    if not split_vanilla:
                        candidate = base.clone()
                    candidate[part] += distance * direction
                    directions.append(direction)
                    if split_vanilla:
                        continue
                    policy = copy.deepcopy(self.policy)
                    vector_to_parameters(candidate, policy.parameters())
                    policies.append(policy)
                if split_vanilla and active_partitions:
                    # Combine tensor-scaled perturbations into one comparison.
                    policy = copy.deepcopy(self.policy)
                    vector_to_parameters(candidate, policy.parameters())
                    policies.append(policy)
                n = len(self.seeds)
                counts = np.zeros(n, dtype=int)
                sample_seeds = np.zeros(n, dtype=np.uint32)
                if self.diagnostics_enabled:
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [self.training['perturbation_seed'], iteration, 917]))
                    counts = rng.multinomial(self.diagnostic_samples, np.full(n, 1 / n))
                    sample_seeds = rng.integers(2**32, size=n, dtype=np.uint32)
                # One group per coupling seed; exactly one trajectory per policy.
                jobs = [(self.env_config, self.config, policies, seed,
                         int(counts[c]), int(sample_seeds[c]))
                        for c, seed in enumerate(self.seeds)]
                results = list(pool.map(evaluate_group, jobs)) if pool else list(map(evaluate_group, jobs))
                policy_total_costs = [math.fsum(r['trajectories'][i]['cost'] for r in results)
                                      for i in range(len(policies))]
                policy_total_times = [math.fsum(r['trajectories'][i]['elapsed'] for r in results)
                                      for i in range(len(policies))]
                scores = [cost / elapsed for cost, elapsed in zip(policy_total_costs, policy_total_times)]
                if not all(math.isfinite(score) for score in scores):
                    raise RuntimeError('Nonfinite evaluation score')
                accepted = [score < scores[0] for score in scores[1:]]
                updated = base.clone()
                partition_acceptance = accepted * len(active_partitions) if split_vanilla else accepted
                for index, direction, accept in zip(active_partitions, directions, partition_acceptance):
                    if accept:
                        updated[self.partitions[index]] += self.training['update_ratio'] * distances[index] * direction
                vector_to_parameters(updated, self.policy.parameters())
                # Each step is one simulated event, including the first arrival
                # and the final departure. Count baseline and all candidates.
                trajectory_steps = [trajectory['steps'] for result in results
                                    for trajectory in result['trajectories']]
                total_sampled_steps = sum(trajectory_steps)
                cumulative_sampled_steps += total_sampled_steps
                record = dict(iteration=iteration, perturbation_ratio=ratio,
                              renewal_cycles=self.renewal_cycles,
                              renewal_max_steps=self.renewal_max_steps,
                              policy_total_holding_costs=policy_total_costs,
                              policy_total_elapsed_times=policy_total_times,
                              trajectory_steps=trajectory_steps,
                              total_sampled_steps=total_sampled_steps,
                              average_trajectory_steps=total_sampled_steps / len(trajectory_steps),
                              cumulative_sampled_steps=cumulative_sampled_steps,
                              average_sampled_steps_per_iteration=cumulative_sampled_steps / (iteration + 1),
                              para_maxima=para_maxima, perturbation_distances=distances,
                              active_partitions=active_partitions, scores=scores, accepted=accepted)
                record.update(
                    group_shared_steps=[r['shared_steps'] for r in results],
                    standby_moves=[r['standby_moves'] for r in results],
                    trajectory_shared_steps=[t['shared_steps'] for r in results for t in r['trajectories']],
                    trajectory_completed=[t['completed'] for r in results for t in r['trajectories']],
                    trajectory_order='cycle-major, original then perturbed policies')
                if self.diagnostics_enabled:
                    queues = torch.from_numpy(np.concatenate([r['samples'] for r in results]))
                    comparisons = [active_partitions] if split_vanilla and active_partitions else active_partitions
                    record['policy_diagnostics'] = policy_diagnostics(policies, queues, comparisons)
                with (self.output_dir / 'history.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                log_progress(f'{label} finished: {record}')
            torch.save(self.policy.state_dict(), self.output_dir / 'final_policy.pt')
        finally:
            if pool:
                # cancel_futures was added in Python 3.9.
                options = {'cancel_futures': True} if sys.version_info >= (3, 9) else {}
                pool.shutdown(wait=True, **options)

    def pre_train_eval(self):
        """Match parallel_eval.pre_train_eval's scalar queue statistics once."""
        if not self.pretrain_evaluation_enabled:
            # Identity normalization persists in existing checkpoint buffers,
            # so evaluation and restored policies also receive raw queue values.
            self.policy.update_mean_std(0., 1.)
            torch.save(self.policy.state_dict(), self.output_dir / 'initial_policy.pt')
            log_progress('Pre-training evaluation disabled; using raw queue inputs (mean=0, std=1)')
            return
        if PRETRAIN_EVALUATION_PATH.is_file():
            record = json.loads(PRETRAIN_EVALUATION_PATH.read_text())
            mean = float(record['mean_queue_length'])
            std = float(record['std_queue_length'])
            if not math.isfinite(mean) or not math.isfinite(std) or std < 0:
                raise ValueError('Cached pretraining mean/std must be finite with std >= 0')
            self.policy.update_mean_std(mean, std)
            (self.output_dir / 'pretrain_evaluation.json').write_text(json.dumps(record) + '\n')
            torch.save(self.policy.state_dict(), self.output_dir / 'initial_policy.pt')
            log_progress(f'Loaded normalization from {PRETRAIN_EVALUATION_PATH}; skipping pre-training evaluation')
            return
        length = self.env_config['test_T']
        if not isinstance(length, int) or length <= 0:
            raise ValueError('env.test_T must be a positive integer')
        # PPO train.py builds exactly 100 test environments, independently of
        # its training actor count and of ZO's comparison trajectory count.
        seed = self.config['env']['test_seed']
        jobs = [(self.env_config, self.config, self.policy, s)
                for s in range(seed, seed + 100)]
        workers = min(48, self.training['max_cpus'], os.cpu_count() or 1, len(jobs))
        log_progress(f'Pre-training evaluation started: 100 environments, {length} events each')
        if workers > 1:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate_pretrain_trajectory, jobs))
        else:
            results = list(map(evaluate_pretrain_trajectory, jobs))
        trajectory_means = torch.cat([torch.as_tensor(result) for result in results])
        queue_means = trajectory_means.mean(dim=0)
        # PPO uses the sample std ACROSS per-queue trajectory-averaged means,
        # not the std of observations or a separate normalization per queue.
        mean, std = queue_means.mean(), queue_means.std()
        self.policy.update_mean_std(mean, std)
        record = dict(environments=100, trajectory_events=length, first_seed=seed,
                      queue_means=queue_means.tolist(), mean_queue_length=float(mean),
                      std_queue_length=float(std),
                      total_queue_mean=float(trajectory_means.sum(-1).mean()))
        (self.output_dir / 'pretrain_evaluation.json').write_text(json.dumps(record) + '\n')
        torch.save(self.policy.state_dict(), self.output_dir / 'initial_policy.pt')
        log_progress(f'Pre-training evaluation finished: {record}')
