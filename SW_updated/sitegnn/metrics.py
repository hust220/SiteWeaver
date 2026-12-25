"""Recompute held-out metrics from residue logits."""
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import results, rows


def scores(y, z):
    return float(roc_auc_score(y, z)), float(average_precision_score(y, z))


def evaluate(task):
    proteins, labels, logits = [], [], []
    for fold in range(10):
        for _, data in results(task, fold):
            keep = ~data['ignore']
            if task == 'allosteric':
                keep &= ~data['active']
            y, z = data['label'][keep], data['logit'][keep]
            labels.append(y)
            logits.append(z)
            if 0 < y.sum() < len(y):
                proteins.append(scores(y, z))
    pooled = scores(np.concatenate(labels), np.concatenate(logits))
    return (*map(mean, zip(*proteins)), *pooled)


def report():
    fields = ['protein_auroc', 'protein_ap', 'micro_auroc', 'micro_ap']
    print('task', *fields)
    for row in rows('summary.csv'):
        task = row['task']
        actual = evaluate(task)
        print(task, *(f'{v:.8f}' for v in actual), flush=True)
        np.testing.assert_allclose(actual, [float(row[k]) for k in fields], atol=1e-10, rtol=0)
