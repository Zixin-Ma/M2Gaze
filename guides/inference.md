[M2Gaze](../README.md) / Inference

# Predict gaze targets for one capture

This example uses `group_01/run_01` and `checkpoints/group_01.pt`, the [selector trained on groups 02 and 03](reproduction.md#train-and-evaluate). Run both steps from the repository root in the [scene environment](installation.md#rgb-preparation).

## Prepare one capture

```bash
set -o pipefail
mkdir -p runs/single
python -m m2gte.perception prepare \
  --data-root ../M2Gaze_data --runs group_01/run_01 \
  --work-dir runs/m2gte/rgb --weights ../weights \
  --unigaze-repo ../UniGaze --moge-repo ../MoGe \
  --gaze-python .venv-gaze/bin/python --device cuda | tee runs/single/prepare.log
```

## Predict from prepared inputs

After preparation succeeds, the last line of the log gives the path to `inputs.json`. Keep the manifest and its `selector_inputs/` directory together.

```bash
python -m m2gte.perception predict \
  --manifest "$(tail -n 1 runs/single/prepare.log)" \
  --checkpoint checkpoints/group_01.pt --device cuda \
  --output runs/single/predictions.json
```

In `runs/single/predictions.json`, each successful track has a 3D target in vehicle coordinates (`target_vehicle_m`) and pixel projections (`projections_px`). Check image bounds before drawing projections. Rows marked `no_person` or `no_candidates` have no prediction.
