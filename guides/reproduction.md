[M2Gaze](../README.md) / Reproduction

# M2GTE on M2Gaze

Run `python prepare.py` once before either workflow. It builds 3D candidates and visual features from the downloaded RGB images. The original candidate and feature files are unavailable, so results with regenerated inputs may differ from [Table 1](https://zixin-ma.github.io/M2Gaze/#results).

| Workflow | Evaluation command | Report |
| --- | --- | --- |
| Pretrained selectors | `python evaluate.py` | `runs/m2gte/pretrained.json` |
| Newly trained selectors | `python evaluate.py --checkpoints checkpoints` | `runs/m2gte/custom.json` |

## Prepare captures

Finish [installation](installation.md) and [extraction](dataset.md). The following command spells out the defaults of `python prepare.py`.

```bash
python prepare.py \
  --data-root ../M2Gaze_data --work-dir runs/m2gte \
  --weights ../weights --unigaze-repo ../UniGaze --moge-repo ../MoGe \
  --gaze-python .venv-gaze/bin/python
```

Add `--runs group_01/run_01` for an initial check. Each completed capture gets an index under `runs/m2gte/packed/`. Repeating the command skips completed indexes. Use a new `--work-dir` if you change the data, model weights or preprocessing. Pass the same `--data-root` and `--work-dir` to preparation, training and evaluation.

RGB preparation can use substantial disk space. Measure the first capture before scheduling the remaining runs. The original selector arrays alone occupied about 12.75 GB in decimal units. Intermediate geometry, masks, descriptors and per-track files require additional storage.

The [perception pipeline](../m2gte/perception/pipeline.py) builds candidates from calibrated RGB. After it finishes, [the matching code](../benchmark/cache.py) assigns tracks to seats by maximizing mean face-box IoU over shared views. Assignments below 0.15 are rejected. The model only receives local points, appearance features and a mask. Annotations provide supervision and scoring. Unmatched and empty events remain in the evaluation population.

## Train and evaluate

Use the [pretrained selectors](checkpoints.md#m2gte-selector) for evaluation, or train a new selector from scratch for each fold. Both workflows reuse the inputs from `prepare.py`.

| Held out | Training groups | Seed | Original train events | Original valid 3D outputs |
| --- | --- | ---: | ---: | ---: |
| group_01 | 02, 03 | 17 | 13,190 | 6,595 |
| group_02 | 01, 03 | 18 | 13,189 | 6,596 |
| group_03 | 01, 02 | 19 | 13,191 | 6,594 |

Each test fold contains 6,600 events from eight identities. The other sixteen identities train the selector. The training defaults are batch size 64, AdamW with learning rate 0.0003 and weight decay 0.01, cosine decay over 30 epochs, and gradient norm clipping at 1.0. The [loss](../m2gte/losses.py) combines expected risk and geometric cost-aware ranking. The fixed final epoch is evaluated without selecting on test results.

### Pretrained evaluation

```bash
python evaluate.py
```

### Training from scratch

```bash
python train.py
python evaluate.py --checkpoints checkpoints
```

Use `python train.py --fold group_01` to train one fold. All three checkpoints are required for full evaluation. To keep a second run separate, pass `--output checkpoints/run2` to training and `--checkpoints checkpoints/run2 --output runs/m2gte/run2.json` to evaluation. Changing the training batch size or epoch count changes the training protocol.

## Reading the results

The [evaluation code](../benchmark/metrics.py) pools individual events across folds. Relative 2D error is the Euclidean pixel displacement after dividing each component by image width or height. It is scored only for in-frame predictions with positive depth. IFR divides the number of in-frame outputs by the number of fixed 2D views. Relative 3D error divides the position error by the annotated eye-to-target distance. OR divides valid 3D outputs by all events. Angular error compares the annotated gaze direction with the direction from the estimated eye origin to the predicted point.

## Recompute the published metrics

To check the M2GTE row in Table 1 without running the models, install NumPy and SciPy and use the [dataset annotations](dataset.md). With the extracted groups in `../M2Gaze_data/`, run the following command.

```bash
python evaluate.py --replay
```

Alternatively, use `python evaluate.py --replay --data-root ../M2Gaze_download` to read the three original ZIPs directly. Both commands write `runs/m2gte/replay.json`.

The scorer combines [saved predictions](../benchmark/predictions.json.gz), [fixed target views](../benchmark/cameras.json.gz) and local annotations. This check matched all eight reported values across 19,800 events. Full RGB inference and three new 30-epoch training runs have yet to be verified end to end.
