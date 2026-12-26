# SiteWeaver site prediction

We moved from fixed training, validation, and test splits to **stratified 10-fold cross-validation at the protein level**. In the original active-site and allosteric-site splits, 95 of 116 test structures (82%) shared a UniProt ID with a training structure. We now group proteins by sequence identity and keep each group in one fold. This reduces leakage between related structures and gives a more conservative estimate of performance on unseen proteins.

Each run uses eight folds for training, one for validation, and one for testing. Active and allosteric prediction share the same 1,160 structures and fold assignments. Cryptic prediction uses 1,107 structures. [Active and allosteric assignments](allobench_groups.csv) · [Cryptic assignments](cryptic_groups.csv) · [Test and validation folds](folds.csv)

## Ablation arms

We compared three sets of inputs on the same folds for each task.

| Arm | Inputs |
|---|---|
| Base | 29 structural features per node |
| Base + Pocket | Base plus the pretrained YuelPocket probability |
| Base + Pocket + ENM | Base + Pocket plus a task- and fold-specific panel of elastic network model (ENM) features |

The final allosteric arm also receives annotated active-site membership, so its comparison with Base + Pocket reflects both input changes. Across all three tasks, the selected panels use 225 distinct ENM channels. The results table reports micro and macro AUROC and AUPRC for all nine comparisons. [Ablation results](metrics.csv) · [Selected channels](selected_enm_channels.txt) · [Panels by fold](channels.csv)

## Architecture and training

The GNN represents each residue with two nodes. Eight gated message-passing layers update node and edge features, and the mean of the two node logits gives the residue score. The hidden width is 64 for active sites and 128 for cryptic and allosteric sites. In the ENM arm, a learned projection maps the selected channels to 16 features per residue before message passing.

Training uses AdamW with a learning rate of 0.0001, batches of two proteins, and a loss combining weighted binary cross-entropy with soft Dice loss. Checkpoint selection uses validation scores averaged by protein family. [Model](sitegnn/model.py) · [Trainer](sitegnn/train.py)

The checkout includes prepared graphs, ENM features, and residue labels for all ten folds. To train the final active-site model for test fold 0, run these commands from this directory with Python 3.10:

```bash
python -m pip install -r requirements.txt
python -m sitegnn --threads 8 train active 0 outputs/active-fold00
```

Use `allosteric` or `cryptic` for the other tasks and a fold number from 0 to 9. Run `python -m sitegnn evaluate` to reproduce the selected models’ metrics from the saved held-out predictions. Pretrained checkpoints are distributed in the companion `final.zip`.
