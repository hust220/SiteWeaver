"""Fit a task with the released feature panel and homology split."""
import csv
import math
from collections import defaultdict
from statistics import mean
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import config, dataset, features, rows
from .metrics import scores
from .model import Predictor


def loss(logits, y):
    positives = y.sum()
    weight = ((len(y) - positives) / (positives + 1e-6)).clamp(1, 100)
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=weight)
    p = logits.sigmoid()
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + positives + 1)
    return bce + 0.2 * dice


def collate(items):
    nodes, indices, edges, ranks, targets, masks = [], [], [], [], [], []
    offset = 0
    for _, (x, index, e, enm), y, mask in items:
        nodes.append(x)
        indices.append(index + offset)
        offset += len(x)
        edges.append(e)
        ranks.append(enm)
        targets.append(y)
        masks.append(mask)
    graph = torch.cat(nodes), torch.cat(indices, 1), torch.cat(edges), torch.cat(ranks)
    return graph, torch.cat(targets), torch.cat(masks)


def split(task, fold, panel, validation):
    group_file = 'cryptic_groups.csv' if task == 'cryptic' else 'allobench_groups.csv'
    groups = {r['complex_id'].upper(): r['group'] for r in rows(group_file)}
    train, val = [], []
    for i in range(10):
        if i == fold:
            continue
        for pid, sample, record in dataset(task, i):
            target = torch.tensor(record['label'], dtype=torch.float32)
            keep = torch.tensor(~record['ignore'])
            item = groups[pid], features(sample, task, panel), target, keep
            (val if i == validation else train).append(item)
    return train, val


@torch.no_grad()
def validate(model, val):
    model.eval()
    by_group = defaultdict(list)
    for group, graph, y, keep in val:
        labels = y[keep].numpy()
        if 0 < labels.sum() < len(labels):
            by_group[group].append(scores(labels, model(*graph)[keep].numpy()))
    if not by_group:
        raise ValueError('No two-class validation proteins')
    return tuple(mean(mean(pair[i] for pair in group) for group in by_group.values())
                 for i in range(2))


def smooth(history, field):
    return [mean(float(r[field]) for r in history[max(i-2, 0):i+1])
            for i in range(len(history))]


def choose(history):
    ap = smooth(history, 'family_ap')
    auc = smooth(history, 'family_auc')
    cutoff = max(ap) - 0.005
    return 1 + max((i for i, v in enumerate(ap) if v >= cutoff), key=auc.__getitem__)


def fit(task, fold, out, epochs=60):
    row, panel = config(task, fold)
    out.mkdir(parents=True, exist_ok=False)
    train, val = split(task, fold, panel, int(row['validation_fold']))
    torch.manual_seed(42)
    model = Predictor(task, len(panel))
    batches = DataLoader(train, batch_size=2, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW([
        dict(params=[p for p in model.parameters() if p.ndim > 1], weight_decay=0.1),
        dict(params=[p for p in model.parameters() if p.ndim <= 1], weight_decay=0.0)
    ], lr=1e-4)
    total = 60 * len(batches)
    warmup = round(0.05 * total)

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / (total - warmup)
        return 0.01 + 0.495 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    history, reference, reset = [], -math.inf, 0
    with TemporaryDirectory(dir=out) as tmp:
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for graph, y, keep in batches:
                opt.zero_grad(set_to_none=True)
                objective = loss(model(*graph)[keep], y[keep])
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 25, error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                losses.append(objective.item())
            auc, ap = validate(model, val)
            history.append(dict(epoch=epoch, loss=mean(losses), family_auc=auc, family_ap=ap))
            print(history[-1], flush=True)
            torch.save(model.state_dict(), Path(tmp) / f'{epoch}.pt')
            current = smooth(history, 'family_ap')[-1]
            if current >= reference + 0.001:
                reset, reference = epoch, current
            if epoch >= 20 and epoch - reset >= 15:
                break
        best = choose(history)
        (Path(tmp) / f'{best}.pt').replace(out / f'{task}_fold{fold:02}_epoch{best:02}.pt')
    with (out / 'history.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
