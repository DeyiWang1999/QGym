"""Train ZO using paired cumulative-cost comparisons.

Example:
    python RL/PPO/ZO_pdl_train.py ZO n_model --stationary_length 100000 \
        --transient 10000 --sample_number 1000 --max_coupled_steps 100000 \
        --clip_fraction 0.01 --output-dir RL/PPO/n_model_pdl

clip_fraction is a fraction: 0.005 excludes the largest 0.5% by absolute value.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import yaml
from RL.PPO.ZO_pdl_trainer import PDLZerothOrderTrainer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy_config', nargs='?', default='ZO')
    parser.add_argument('env_config', nargs='?', default='reentrant_2')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--stationary_length', type=int, required=True)
    parser.add_argument('--transient', type=int, required=True)
    parser.add_argument('--sample_number', type=int, required=True)
    parser.add_argument('--max_coupled_steps', type=int, default=None)
    parser.add_argument('--clip_fraction', type=float, default=0.0)
    args = parser.parse_args(argv)

    def read_config(name, directory):
        path = Path(name)
        if path.suffix != '.yaml':
            path = path.with_suffix('.yaml')
        if not path.is_absolute():
            path = directory / path
        with path.open() as stream:
            return yaml.safe_load(stream)

    config = read_config(args.policy_config, ROOT / 'RL' / 'policy_configs')
    env_config = read_config(args.env_config, ROOT / 'configs' / 'env')
    options = {key: getattr(args, key) for key in (
        'stationary_length', 'transient', 'sample_number', 'max_coupled_steps', 'clip_fraction')}
    output = args.output_dir or ROOT / 'RL' / 'PPO' / (env_config['name'] + '_pdl')
    try:
        trainer = PDLZerothOrderTrainer(env_config, config, output, **options)
    except ValueError as error:
        parser.error(str(error))
    print('Using up to {} CPUs; saving to {}'.format(trainer.workers, output), flush=True)
    trainer.train()


if __name__ == '__main__':
    main()
