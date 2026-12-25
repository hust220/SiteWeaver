"""Command line for the three frozen predictors."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from .data import ARTIFACT_ROOT, TASKS, config, dataset, features, rows
from .metrics import report
from .model import Predictor
from .train import choose, fit


def load(task, fold, checkpoint=None):
    row, panel = config(task, fold)
    path = checkpoint or ARTIFACT_ROOT / row['checkpoint']
    if checkpoint is None and hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError(f'Checkpoint digest mismatch for {path}')
    model = Predictor(task, len(panel))
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval(), panel


@torch.inference_mode()
def check(full):
    for task in TASKS:
        group_file = 'cryptic_groups.csv' if task == 'cryptic' else 'allobench_groups.csv'
        registry = rows(group_file)
        groups = {}
        for row in registry:
            if groups.setdefault(row['group'], row['fold']) != row['fold']:
                raise ValueError('Homology group spans multiple folds')
        for fold in range(10):
            row, _ = config(task, fold)
            history = rows(Path(row['checkpoint']).parent / 'history.csv')
            if choose(history) != int(row['epoch']) or int(row['validation_fold']) == fold:
                raise ValueError(f'Inconsistent fold metadata for {task} {fold}')
            model, panel = load(task, fold)
            expected = {r['complex_id'].upper() for r in registry if int(r['fold']) == fold}
            for i, (pid, sample, record) in enumerate(dataset(task, fold)):
                expected.remove(pid)
                inputs = features(sample, task, panel)
                if full or i == 0:
                    actual = model(*inputs).numpy()
                    np.testing.assert_allclose(actual, record['logit'], rtol=1e-5, atol=1e-5,
                                               err_msg=f'{task} fold {fold} {pid}')
            if expected:
                raise ValueError(f'Missing proteins {expected}')
            print(task, fold, 'OK', flush=True)


@torch.inference_mode()
def predict(args):
    model, panel = load(args.task, args.fold, args.checkpoint)
    with np.load(args.input) as archive:
        sample = dict(archive)
    logits = model(*features(sample, args.task, panel))
    with args.output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['key', 'logit', 'sigmoid', 'eligible'])
        for i, key in enumerate(sample['key']):
            eligible = args.task != 'allosteric' or not sample['active'][i]
            writer.writerow([key, logits[i].item(), logits[i].sigmoid().item(), int(eligible)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=2)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('evaluate')
    commands.add_parser('check').add_argument('--full', action='store_true')
    for name in ['example', 'predict', 'train']:
        sub = commands.add_parser(name)
        sub.add_argument('task', choices=TASKS)
        sub.add_argument('fold', type=int, choices=range(10))
        if name == 'predict':
            sub.add_argument('input', type=Path)
            sub.add_argument('--checkpoint', type=Path)
        sub.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == 'evaluate':
        report()
    elif args.command == 'check':
        check(args.full)
    elif args.command == 'example':
        pid, sample, _ = next(dataset(args.task, args.fold))
        with args.output.open('xb') as file:
            np.savez_compressed(file, **sample)
        print(pid, args.output)
    elif args.command == 'predict':
        predict(args)
    else:
        fit(args.task, args.fold, args.output)


if __name__ == '__main__':
    main()
