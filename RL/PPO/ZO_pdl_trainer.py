"""ZO updates selected using the queue-only coupled PDL sampling procedure.

Shares initialization, behavioral cloning, normalization and perturbation rules
with ZO_trainer. Each iteration collects one fresh time-weighted stationary
queue dataset, shared by all candidates and discarded afterwards. Samples use
cumulative holding-cost differences, NOT time-average differences. Samples that
hit the step cap are discarded. Clipping excludes ceil(clip_fraction * completed
samples) samples with the largest absolute differences. A candidate is accepted
only if at least one sample remains and its retained sum is negative. Discarding
or clipping never removes simulation effort from sample complexity.

Training sample_steps = stationary events + shared coupled steps across ALL
candidates/samples (including clipped and capped samples). Each shared step
advances two trajectories; trajectory_advance_steps reports that alternate
accounting. Normalization pre-evaluation steps are reported separately.
Detailed sample records remain in memory; only training history and the
sample-complexity summary are written to disk.
Each candidate/sample pair is a separate process-pool task. Results are consumed
as they finish, then sorted by sample index before aggregation for reproducibility.
"""
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from RL.PPO.ZO_trainer import (
    PRETRAIN_EVALUATION_PATH, ZerothOrderTrainer, log_progress,
    perturbation_ratio, policy_diagnostics,
)
from RL.PPO.pdl import advance, atomic_json, candidate, replicate, reset_environment, sample_action


def derived_seed(seed, iteration, stream, index=0):
    return int(np.random.SeedSequence([seed, iteration, stream, index]).generate_state(1)[0])


@torch.no_grad()
def stationary_dataset(policy, config, env_config, length, transient, seed, initial, progress):
    env = reset_environment(config, env_config, initial, seed)
    generator = torch.Generator().manual_seed(seed)
    occupation = {}
    for step in range(length):
        queues = env.env_state.queues
        key = tuple(int(q) for q in queues.reshape(-1).tolist())
        uniforms = torch.rand((1, policy.s), generator=generator, dtype=torch.float64)
        action = sample_action(policy, queues, uniforms)
        plan = candidate(env, action)
        dt = plan[0]
        advance(env, action, plan, dt)
        if not math.isfinite(dt) or dt < 0:
            raise RuntimeError('Invalid stationary event duration')
        if step >= transient and dt > 0:
            occupation[key] = occupation.get(key, 0.0) + dt
        if (step + 1) % 1000 == 0 or step + 1 == length:
            progress(step + 1)
    if not occupation:
        raise RuntimeError('Stationary dataset has no positive post-transient occupation time')
    queues = np.asarray(list(occupation), dtype=np.int64)
    weights = np.asarray(list(occupation.values()), dtype=np.float64)
    if not np.isfinite(weights.sum()):
        raise RuntimeError('Nonfinite stationary occupation time')
    return queues, weights


def initialize_worker(context):
    global _context
    torch.set_num_threads(1)
    _context = context


def worker_sample(job):
    return evaluate_sample(_context, job)


@torch.no_grad()
def evaluate_sample(context, job):
    policies, config, env_config, queues, rows, seeds, limit = context
    candidate_index, index = job
    row = int(rows[index])
    record = replicate(policies[0], policies[candidate_index + 1], config, env_config,
                       torch.tensor(queues[row:row + 1]).float(), int(seeds[index]), limit)
    # Explicitly use cumulative costs, independently of pdl.py's report metric.
    difference = record['comparison_cost'] - record['baseline_cost']
    record['cost_difference'] = None if record['status'] == 'incomplete' else difference
    if record['status'] == 'incomplete':
        record['partial_cost_difference'] = difference
    record.update(sample_index=index, dataset_row=row)
    return candidate_index, record


def parallel_samples(pool, jobs, workers):
    """One task per sample; consume finished tasks without waiting for slow ones."""
    jobs = iter(jobs)
    pending = set()

    def submit_next():
        job = next(jobs, None)
        if job is not None:
            pending.add(pool.submit(worker_sample, job))

    for _ in range(2 * workers):
        submit_next()
    try:
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                submit_next()
                yield result
    finally:
        for future in pending:
            future.cancel()


def summarize_samples(records, clip_fraction):
    """Discard capped samples, then clip a fraction of the completed samples."""
    incomplete = sum(r['status'] == 'incomplete' for r in records)
    completed = [r for r in records
                 if r['status'] != 'incomplete' and r['cost_difference'] is not None]
    values = np.asarray([r['cost_difference'] for r in completed], dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError('Nonfinite PDL cost difference')
    count = int(math.ceil(clip_fraction * len(completed)))
    ordered = sorted(completed, key=lambda r: (-abs(r['cost_difference']), r['sample_index']))
    excluded = {r['sample_index'] for r in ordered[:count]}
    retained = [r['cost_difference'] for r in completed if r['sample_index'] not in excluded]
    total = math.fsum(retained) if retained else None
    return dict(raw_sum=math.fsum(values), clipped_sum=total,
                excluded_sample_indices=sorted(excluded), retained_samples=len(retained),
                completed_samples=len(completed), clipped_samples=len(excluded),
                incomplete_samples=incomplete, accepted=total is not None and total < 0,
                coupled_steps=sum(r['steps'] for r in records))


class PDLZerothOrderTrainer(ZerothOrderTrainer):
    def __init__(self, env_config, config, output_dir, *, stationary_length,
                 transient, sample_number, max_coupled_steps=None, clip_fraction=0.0):
        if type(stationary_length) is not int or stationary_length <= 0:
            raise ValueError('stationary_length must be positive')
        if type(transient) is not int or not 0 <= transient < stationary_length:
            raise ValueError('Require 0 <= transient < stationary_length')
        if type(sample_number) is not int or sample_number <= 0:
            raise ValueError('sample_number must be positive')
        if max_coupled_steps is not None and (type(max_coupled_steps) is not int or max_coupled_steps <= 0):
            raise ValueError('max_coupled_steps must be positive or omitted')
        if not math.isfinite(clip_fraction) or not 0 <= clip_fraction < 1:
            raise ValueError('clip_fraction must be in [0, 1)')
        if math.ceil(clip_fraction * sample_number) >= sample_number:
            raise ValueError('clip_fraction would exclude every sample')
        if env_config['lam_type'] not in ('constant', 'hyper'):
            raise ValueError('Stationary sampling requires time-independent arrivals')
        options = dict(stationary_length=stationary_length, transient=transient,
                       sample_number=sample_number, max_coupled_steps=max_coupled_steps,
                       clip_fraction=clip_fraction)
        config = copy.deepcopy(config)
        config['pdl'] = options
        super().__init__(env_config, config, output_dir)
        # PDL parallelism is over samples, not the old evaluation trajectories.
        self.workers = min(48, self.training['max_cpus'], os.cpu_count() or 1)
        self.pdl = options
        self.total_sample_steps = 0
        self.total_coupled_steps = 0
        self.completed_iterations = 0
        self.pretrain_sample_steps = 0

    def save_summary(self, status):
        atomic_json(self.output_dir / 'sample_complexity.json', dict(
            status=status, completed_iterations=self.completed_iterations,
            total_sample_steps=self.total_sample_steps,
            total_coupled_steps=self.total_coupled_steps,
            total_trajectory_advance_steps=self.total_sample_steps + self.total_coupled_steps,
            pretrain_evaluation_steps=self.pretrain_sample_steps,
            total_sample_steps_including_pretrain=self.total_sample_steps + self.pretrain_sample_steps,
            step_definition='stationary events + shared coupled steps, including clipped/capped samples',
            pdl=self.pdl))

    def evaluate_candidates(self, policies, iteration):
        """One dataset per original policy; no dataset is written to disk."""
        options = self.pdl
        seed = derived_seed(self.config['env']['train_seed'], iteration, 0)
        report = dict(iteration=iteration, metric='cumulative_holding_cost_difference',
                      dataset_seed=seed, stationary_steps=0, coupled_steps=0, sample_steps=0,
                      status='collecting', pdl=options,
                      comparisons=[dict(candidate_index=i, records=[]) for i in range(len(policies) - 1)])

        def progress(steps):
            self.total_sample_steps += steps - report['stationary_steps']
            report.update(stationary_steps=steps, sample_steps=steps)
            self.save_summary('running')
            log_progress('Iteration {} stationary dataset: {}/{}'.format(
                iteration + 1, steps, options['stationary_length']))

        initial = self.states[0].queues.clone()
        queues, weights = stationary_dataset(policies[0], self.config, self.env_config,
            options['stationary_length'], options['transient'], seed, initial, progress)
        cumulative = np.cumsum(weights / weights.sum())
        cumulative[-1] = 1.0
        rng = np.random.default_rng(derived_seed(self.config['env']['train_seed'], iteration, 1))
        rows = np.searchsorted(cumulative, rng.random(options['sample_number']), side='right')
        seeds = [derived_seed(self.config['env']['train_seed'], iteration, 2, i)
                 for i in range(options['sample_number'])]
        context = (policies, self.config, self.env_config, queues, rows, seeds, options['max_coupled_steps'])
        job_count = (len(policies) - 1) * options['sample_number']
        jobs = ((i, sample) for sample in range(options['sample_number'])
                for i in range(len(policies) - 1))
        workers = min(self.workers, job_count)
        pool = None
        report.update(status='sampling', dataset_states=len(queues), dataset_total_time=float(weights.sum()))
        log_progress('Evaluating {} PDL samples with {} workers (one sample per task)'.format(job_count, workers))
        last_progress = time.monotonic()
        received = 0
        try:
            if workers > 1:
                pool = ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'),
                                           initializer=initialize_worker, initargs=(context,))
                results = parallel_samples(pool, jobs, workers)
            else:
                results = (evaluate_sample(context, job) for job in jobs)
            for candidate_index, record in results:
                comparison = report['comparisons'][candidate_index]
                comparison['records'].append(record)
                steps = record['steps']
                report['coupled_steps'] += steps
                report['sample_steps'] += steps
                self.total_sample_steps += steps
                self.total_coupled_steps += steps
                received += 1
                if len(comparison['records']) == options['sample_number']:
                    # Stable reporting and arithmetic regardless of completion order.
                    comparison['records'].sort(key=lambda r: r['sample_index'])
                    comparison.update(summarize_samples(comparison['records'], options['clip_fraction']))
                if received % 100 == 0 or received == job_count or time.monotonic() - last_progress >= 10:
                    self.save_summary('running')
                    log_progress('Iteration {}: {}/{} samples completed, {} coupled steps'.format(
                        iteration + 1, received, job_count, report['coupled_steps']))
                    last_progress = time.monotonic()
        finally:
            if pool:
                kwargs = {'cancel_futures': True} if sys.version_info >= (3, 9) else {}
                pool.shutdown(wait=True, **kwargs)
        report.update(status='complete', trajectory_advance_steps=report['stationary_steps'] + 2 * report['coupled_steps'])
        diagnostics = None
        if self.diagnostics_enabled:
            rng = np.random.default_rng(derived_seed(self.config['env']['train_seed'], iteration, 3))
            selected = np.searchsorted(cumulative, rng.random(self.diagnostic_samples), side='right')
            diagnostics = torch.tensor(queues[selected]).float()
        return report, diagnostics

    def train(self):
        self.pretrain()
        fresh_pretrain = self.pretrain_evaluation_enabled and not PRETRAIN_EVALUATION_PATH.is_file()
        self.pre_train_eval()
        self.pretrain_sample_steps = 100 * self.env_config['test_T'] if fresh_pretrain else 0
        initial = parameters_to_vector(self.policy.parameters()).detach()
        maxima = [float(initial[part].abs().max()) for part in self.partitions]
        scales, previous = [], 0.0
        for maximum in maxima:
            previous = maximum if maximum != 0 else previous
            scales.append(previous)
        active = [i for i, scale in enumerate(scales) if scale != 0]
        split_vanilla = self.training['mode'] == 'split_vanilla'
        self.save_summary('running')
        try:
            for iteration in range(self.training['total_iterations']):
                log_progress('PDL training iteration {}/{}'.format(iteration + 1, self.training['total_iterations']))
                ratio = perturbation_ratio(self.training, iteration)
                base = parameters_to_vector(self.policy.parameters()).detach().clone()
                torch.save(dict(iteration=iteration, policy_state_dict=self.policy.state_dict(),
                                config=self.config, env_config=self.env_config,
                                initial_states=self.states, evaluation_seeds=self.seeds),
                           self.output_dir / 'original_{:06d}.pt'.format(iteration))
                policies, directions = [copy.deepcopy(self.policy)], []
                distances = [ratio * scale for scale in scales]
                candidate = base.clone()
                for index in active:
                    part = self.partitions[index]
                    direction = torch.randint(0, 2, (part.stop - part.start,), generator=self.generator).float() * 2 - 1
                    if not split_vanilla:
                        candidate = base.clone()
                    candidate[part] += distances[index] * direction
                    directions.append(direction)
                    if not split_vanilla:
                        policy = copy.deepcopy(self.policy)
                        vector_to_parameters(candidate, policy.parameters())
                        policies.append(policy)
                if split_vanilla and active:
                    policy = copy.deepcopy(self.policy)
                    vector_to_parameters(candidate, policy.parameters())
                    policies.append(policy)
                report, diagnostic_queues = self.evaluate_candidates(policies, iteration)
                accepted = [c['accepted'] for c in report['comparisons']]
                updated = base.clone()
                decisions = accepted * len(active) if split_vanilla else accepted
                for index, direction, accept in zip(active, directions, decisions):
                    if accept:
                        updated[self.partitions[index]] += self.training['update_ratio'] * distances[index] * direction
                vector_to_parameters(updated, self.policy.parameters())
                record = dict(iteration=iteration, perturbation_ratio=ratio, para_maxima=maxima,
                              perturbation_distances=distances, active_partitions=active,
                              scores=[0.0] + [c['clipped_sum'] for c in report['comparisons']],
                              score_metric='clipped_sum_of_cumulative_cost_differences', accepted=accepted,
                              stationary_steps=report['stationary_steps'], coupled_steps=report['coupled_steps'],
                              sample_steps=report['sample_steps'], trajectory_advance_steps=report['trajectory_advance_steps'],
                              total_sample_steps=self.total_sample_steps,
                              comparisons=[{k: v for k, v in c.items() if k != 'records'} for c in report['comparisons']])
                if diagnostic_queues is not None:
                    comparisons = [active] if split_vanilla and active else active
                    record['policy_diagnostics'] = policy_diagnostics(policies, diagnostic_queues, comparisons)
                with (self.output_dir / 'history.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
                self.completed_iterations += 1
                self.save_summary('running')
                log_progress('Iteration {}: accepted={}, sample steps={}, total={}'.format(
                    iteration + 1, accepted, report['sample_steps'], self.total_sample_steps))
            torch.save(self.policy.state_dict(), self.output_dir / 'final_policy.pt')
            self.save_summary('complete')
            log_progress('Total training sample steps: {}; pretraining evaluation steps: {}'.format(
                self.total_sample_steps, self.pretrain_sample_steps))
        except (Exception, KeyboardInterrupt):
            self.save_summary('interrupted_or_error')
            raise
