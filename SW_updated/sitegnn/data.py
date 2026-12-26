"""Portable input format and frozen fold definitions."""
import csv
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = Path(os.environ.get('SITEGNN_ARTIFACT_ROOT', ROOT)).expanduser().resolve()
TASKS = ('active', 'cryptic', 'allosteric')


def rows(path):
    with (ROOT / path).open() as handle:
        return list(csv.DictReader(handle))


def config(task, fold):
    def matches(row):
        return row['task'] == task and int(row['fold']) == fold
    row, = filter(matches, rows('folds.csv'))
    panel = sorted(filter(matches, rows('channels.csv')), key=lambda r: int(r['position']))
    names = [r['name'] for r in panel]
    if len(set(names)) != len(panel) or len(panel) != int(row['channels']):
        raise ValueError('Invalid channel panel')
    return row, names


def results(task, fold):
    """Yield contiguous protein blocks, preserving original residue order."""
    with np.load(ARTIFACT_ROOT / task / f'fold{fold:02}' / 'test.npz') as archive:
        data = dict(archive)
    ids = np.array([json.loads(key)[0] for key in data['key']])
    bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    for a, b in zip(bounds, bounds[1:]):
        yield ids[a], {k: v[a:b] for k, v in data.items()}


def features(sample, task, panel):
    names = list(sample['names'])
    n = len(sample['key'])
    node, edge, index, enm = (sample[k] for k in ('node', 'edge', 'edge_index', 'enm'))
    if (not n or node.shape != (2*n, 30) or edge.shape != (len(edge), 5)
            or index.shape != (2, len(edge)) or index.dtype.kind not in 'iu'
            or np.any(index < 0) or np.any(index >= 2*n)
            or enm.shape != (n, len(names)) or len(set(names)) != len(names)
            or not all(np.isfinite(x).all() for x in (node, edge, enm))):
        raise ValueError('Invalid graph or ENM matrix')
    if task == 'allosteric':
        active = sample['active']
        if active.shape != (n,) or not np.isin(active, (0, 1)).all():
            raise ValueError('Expected one binary active flag per residue')
        node = np.column_stack((node, active.repeat(2)))
    selected = enm[:, [names.index(name) for name in panel]]
    return (torch.as_tensor(node, dtype=torch.float32), torch.as_tensor(index, dtype=torch.long),
            torch.as_tensor(edge, dtype=torch.float32), torch.as_tensor(selected, dtype=torch.float32))


def dataset(task, fold):
    source = 'cryptic' if task == 'cryptic' else 'active'
    folder = ROOT / 'data' / source
    names = json.loads((folder / 'features.json').read_text())
    with ZipFile(ARTIFACT_ROOT / 'data' / source / f'{fold}.zip') as graphs:
        for pid, record in results(task, fold):
            with np.load(io.BytesIO(graphs.read(pid + '.npz'))) as archive:
                sample = dict(archive, names=np.array(names))
            np.testing.assert_array_equal(sample['key'], record['key'])
            if task == 'allosteric':
                sample['active'] = record['active']
            yield pid, sample, record
