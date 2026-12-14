[M2Gaze](../README.md) / Reproduction

# Train and evaluate M2GTE on M2Gaze

## Prepare captures

After [installation](installation.md), [extract all three groups](../README.md#data-preparation). Run these commands from the repository root. The first processes one capture so you can check GPU memory and disk usage.

```bash
python prepare.py --runs group_01/run_01
python prepare.py
```

The second command processes all 60 runs, skipping completed captures. If you already prepared all three groups, go straight to training.

Use the same `--data-root` and `--work-dir` for all three scripts. The defaults are `../M2Gaze_data` and `runs/m2gte`. Choose a fresh work directory if you change the images, backbone weights or preprocessing.

## Train and evaluate

Each fold trains on 16 identities and tests on 6,600 events from eight other identities. Use the three folds below for the paper benchmark, even if the dataset manifest lists a fixed `suggested_split`.

| Held-out group | Training groups | Seed |
| --- | --- | ---: |
| `group_01` | 02, 03 | 17 |
| `group_02` | 01, 03 | 18 |
| `group_03` | 01, 02 | 19 |

```bash
python train.py
python evaluate.py --checkpoints checkpoints
```

Training uses AdamW with a batch size of 64, an initial learning rate of 0.0003, weight decay of 0.01, cosine decay and gradient clipping at 1.0. Evaluation uses the final checkpoint at epoch 30.

To train one fold, use `python train.py --fold group_01`. Full evaluation requires `group_01.pt`, `group_02.pt` and `group_03.pt` in `checkpoints/`. For [single-capture inference](inference.md), use the checkpoint named for the held-out group.

## Reading the results

[Evaluation](../benchmark/metrics.py) pools events across folds. `runs/m2gte/custom.json` reports 2D and 3D errors, gaze angle, in-frame rate (IFR) and 3D output rate (OR). Per-event predictions are in `runs/m2gte/custom.predictions.json.gz`.

The original candidate and feature files are unavailable. Rebuilding them from RGB can change the results. We have verified the saved predictions against Table 1. Full RGB training and evaluation remain unverified.

## Recompute the published metrics

To check the M2GTE row in [Table 1](https://zixin-ma.github.io/M2Gaze/#results), run `python evaluate.py --replay` with NumPy, SciPy and the extracted annotations. This scores [saved predictions](../benchmark/predictions.json.gz) without running the model and writes `runs/m2gte/replay.json`. To read the three ZIPs directly, add `--data-root ../M2Gaze_download`.
