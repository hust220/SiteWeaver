"""Small CPU training and inference tests on disjoint held-out examples."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from sitegnn.__main__ import load
from sitegnn.data import TASKS, dataset, features
from sitegnn.train import fit


def small_split(task, fold, panel, validation):
    def subset(i):
        out = []
        for pid, sample, data in dataset(task, i):
            if 0 < data['label'].sum() < len(sample['key']) < 300:
                out.append((pid, features(sample, task, panel),
                            torch.tensor(data['label']).float(), torch.tensor(~data['ignore'])))
            if len(out) == 2:
                return out
        raise ValueError('Too few test structures')
    return subset(1), subset(validation)


class Pipeline(unittest.TestCase):
    def test_fit(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch('sitegnn.train.split', small_split):
            for task in TASKS:
                out = Path(tmp) / task
                fit(task, 0, out, epochs=1)
                model, panel = load(task, 0, next(out.glob('*.pt')))
                _, sample, _ = next(dataset(task, 0))
                with torch.no_grad():
                    logits = model(*features(sample, task, panel))
                self.assertTrue(torch.isfinite(logits).all())
                self.assertEqual(len(logits), len(sample['key']))

    def test_order(self):
        model, panel = load('allosteric', 0)
        _, sample, data = next(dataset('allosteric', 0))
        sample['names'] = sample['names'][::-1]
        sample['enm'] = sample['enm'][:, ::-1]
        with torch.no_grad():
            y = model(*features(sample, 'allosteric', panel))
        np.testing.assert_allclose(y.numpy(), data['logit'], atol=1e-5)
        del sample['active']
        with self.assertRaises(KeyError):
            features(sample, 'allosteric', panel)
