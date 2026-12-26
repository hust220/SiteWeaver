# Protein binding-site prediction with residue graphs

This repository contains three residue-level predictors for active, cryptic and allosteric sites. Each task has ten independently trained models, one per homology-held-out fold. This checkout includes the prepared graphs and ENM features, residue labels, fold assignments, feature panels, training histories and held-out scores. The selected pretrained weights are distributed in the companion final.zip archive. It runs offline after dependency installation.

## Quick start

Run from the directory containing this README. Training, example export and metric evaluation read data directly from this checkout. Leave `SITEGNN_ARTIFACT_ROOT` unset to use it.

Use Python 3.10 for the locally tested dependency line. CPU validation used Python 3.10.19 with the conda PyTorch 2.5.1.post8 build, NumPy 1.26.4 and scikit-learn 1.7.2. The original cluster environment specification is preserved in the archive. These commands use the CPU. Choose fresh output names when repeating the examples.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m sitegnn evaluate
mkdir -p outputs
python -m sitegnn example allosteric 0 outputs/1KV1.npz
python -m sitegnn --threads 8 train active 0 outputs/active-fold00
```

To predict with the released weights or run the frozen-model checks, extract the companion `final.zip` and point the loader to it:

```bash
export SITEGNN_ARTIFACT_ROOT=/path/to/extracted/final
(cd "$SITEGNN_ARTIFACT_ROOT" && sha256sum -c SHA256SUMS)
python -m sitegnn check
python -m sitegnn predict allosteric 0 outputs/1KV1.npz outputs/1KV1.csv
```

The SHA-256 of the companion `final.zip` is `4d3eed61104166c491b07518eb57edaf3ac3aac1074082885c9d72465eb8a435`.

The example exports a complete input for the first held-out protein in fold 0. The prediction CSV contains one row per residue, with its JSON key, raw logit, sigmoid score and eligibility flag. Rank by descending logit. Sigmoid scores are uncalibrated.

Use the same commands with `active` or `cryptic` and a fold number from 0 to 9. For benchmark inference, always use the protein's own held-out fold. There is no single full-data fit. The release starts with prepared graph and ENM features. Generating features from a new PDB requires upstream structure processing, YuelPocket and ENM calculations.

## Development cross-validation results

| Site | Protein AUROC | Protein AP | Micro AUROC | Micro AP |
|---|---:|---:|---:|---:|
| Active | 0.8198 | 0.3452 | 0.7780 | 0.1932 |
| Cryptic | 0.8185 | 0.3995 | 0.8520 | 0.3117 |
| Allosteric | 0.8635 | 0.3106 | 0.8563 | 0.1622 |

Protein metrics average over structures with both classes. Micro metrics pool eligible residues across folds. AP means average precision. The configurations were selected using development comparisons, so the scores are development estimates. Full-precision scores are in [summary.csv](summary.csv) for the selected models and [metrics.csv](metrics.csv) for the ablation comparisons.

## Architecture

Each residue contributes two ordered nodes. Each node carries 29 structural features and a pretrained YuelPocket probability. The allosteric network also receives the annotated active flag on both nodes. Across the 30 final checkpoints, the selected ENM panels contain **225 distinct channels**. The [complete selected ENM channel list](selected_enm_channels.txt) contains one name per line in alphabetical order. For a given task and fold, the loader reads the ordered panel from [channels.csv](channels.csv) and looks up those columns by name in the prepared input. The ENM branch takes their within-protein ranks, projects it to 16 learned values and concatenates them to the node inputs. The projection starts at zero. Missing or ambiguous ENM rows are zero before projection.

| Task | Hidden width | ENM channels | Transform before projection | Node width including log degree |
|---|---:|---:|---|---:|
| Active | 64 | 6–19 | LayerNorm | 47 |
| Cryptic | 128 | 61–118 | Identity | 47 |
| Allosteric | 128 | 4–15 | LayerNorm | 48 |

The network appends log(1 + degree) and embeds nodes and five-dimensional edges with separate two-layer SiLU networks. Eight message-passing blocks update edges from gated endpoint projections, then aggregate gated messages at both endpoints by degree-normalized summation. Each update uses pre-LayerNorm, a residual connection and 10% dropout. The final node representation passes through normalization and a linear map. A LayerNorm, linear, SiLU and scalar linear head scores each node. The mean of each residue's two node logits is its score. See [model.py](sitegnn/model.py).

## Dataset and 10-fold cross-validation

This directory includes the prepared inputs and residue labels for all ten folds of each task. You can train any fold directly from the checkout.

| Task | Structures | Protein-to-fold assignments | Graph and ENM archives | Labels and held-out predictions |
|---|---:|---|---|---|
| Active | 1,160 | [AlloBench groups](allobench_groups.csv) | [Active graphs](data/active/) | [Active folds](active/) |
| Allosteric | Same 1,160 | [AlloBench groups](allobench_groups.csv) | [Shared active graphs](data/active/) | [Allosteric folds](allosteric/) |
| Cryptic | 1,107 | [Cryptic groups](cryptic_groups.csv) | [Cryptic graphs](data/cryptic/) | [Cryptic folds](cryptic/) |

**To identify the training proteins for a run**, find its task and test fold in [folds.csv](folds.csv), then read the `validation_fold` column. In the corresponding group CSV, proteins assigned to the other eight folds form the training set. Each homology group stays in one fold, and each protein serves as a test protein once per task. For example, active fold 0 tests on fold 0, validates on fold 2 and trains on folds 1 and 3–9.

The 20 graph ZIPs are numbered `0.zip` through `9.zip` in each data directory. Each ZIP contains one NPZ per protein with the graph and numeric ENM features. The adjacent `features.json` gives the ENM column names. The graphs use the SiteWeaver structural encoding and pretrained YuelPocket probabilities (eight layers, epoch 23).

Each task has ten directories named `fold00` through `fold09`. Each contains a training history and a `test.npz` with residue keys, labels and held-out logits. The trainer uses the labels for proteins assigned to its training and validation folds. The pretrained checkpoint files are supplied separately in `final.zip`.

### Prepared input contract

Use `example` to inspect a valid NPZ. All arrays must share the same residue ordering. Use numeric or Unicode arrays without Python objects.

| Array | Shape | Meaning |
|---|---|---|
| key | N | JSON strings with protein, chain, residue number, insertion code and optional disambiguating name |
| node | 2N × 30 | Paired structural node vectors followed by the repeated pocket probability |
| edge_index | 2 × E | Zero-based integer source and destination node indices |
| edge | E × 5 | Structural edge features in original graph order |
| names | C | Unique ENM channel names covering the selected panel |
| enm | N × C | Cached within-protein ENM ranks in names order |
| active | N | Binary annotated active-site membership, required for allosteric prediction |

## Training and verification

The unit suite and full checkpoint check below use the extracted pretrained weights.

```bash
python -m unittest -v test_pipeline
python -m sitegnn --threads 8 train active 0 outputs/active-fold00
python -m sitegnn check --full
```

Training uses the released panels and splits. Eight folds train the network, one validates it and one stays held out. The training command creates a new directory with the selected state dictionary and history. Supply its .pt file to `predict` using `--checkpoint PATH` with the matching task and fold. Training can require several GB of RAM. The streamlined initialization and sample order can change retrained weights. Use the shipped weights for the frozen results.

The objective combines batch-weighted binary cross-entropy (positive weight clipped to 1–100) and 0.2 times soft Dice loss. AdamW uses seed 42, batch size 2, learning rate 0.0001, matrix weight decay 0.1, gradient norm cap 25, 5% linear warmup and cosine decay to 1% over 60 epochs. Validation metrics average proteins within each family, then average families equally. Stopping begins at epoch 20 with patience 15 and a 0.001 improvement threshold for smoothed family AP. For selection, take trailing three-epoch means with shorter initial windows. Among epochs within 0.005 of peak smoothed family AP, choose the highest smoothed family AUROC, breaking ties by earliest epoch.

- `evaluate` recomputes the table from held-out logits and checks full-precision values.
- `check` checks split membership, graph alignment, checkpoint hashes and epoch selection, then compares new logits against saved values on one protein per fold. Add `--full` for inference on every protein.
- `python -m unittest -v test_pipeline` fits tiny batches for each task and checks channel ordering.
- Run the checksum command above inside the extracted artifact directory. On macOS use `shasum -a 256 -c SHA256SUMS`.
