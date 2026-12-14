[M2Gaze](../README.md) / Inference

# Inference and implementation

For full three-fold training and evaluation, follow the [benchmark workflow](reproduction.md). This guide covers the lower-level interface for a single capture.

## Score candidates in Python

This example uses random weights to demonstrate the selector interface. Each row in `points` represents a 3D candidate in the predicted-eye coordinate frame. The corresponding feature vector describes its appearance. Each occupant needs at least one valid candidate.

```python
import torch
from m2gte import CandidateTransformer

points = torch.tensor([[[0.0, 0.0, 2.0], [0.2, 0.0, 4.0]]])  # [B, N, 3]
features = torch.zeros(1, 2, 384)  # [B, N, 384]
mask = torch.ones(1, 2, dtype=torch.bool)  # True for valid candidates

model = CandidateTransformer().eval()
with torch.inference_mode():
    prediction = model(points, features, mask)

print(prediction["index"])
print(prediction["point"])
```

The model returns per-candidate `logits` and `probability`, plus the selected `index` and local `point` for each occupant. Use a trained selector for real inference.

## Prepare one capture

Use the [scene environment](installation.md#rgb-preparation) and run from the repository root. The example assumes [group 01](dataset.md) has been extracted to `../M2Gaze_data` and the [weights and source checkouts](checkpoints.md) are in the directories shown below.

```sh
python -m m2gte.perception prepare \
  --data-root ../M2Gaze_data \
  --work-dir ../m2gte_work \
  --runs group_01/run_01 \
  --weights ../weights \
  --unigaze-repo ../UniGaze \
  --moge-repo ../MoGe \
  --gaze-python .venv-gaze/bin/python
```

The first committed frame of each selected run initializes the static cabin. Preparation uses RGB and camera calibration. It computes masks and gaze tracks, encodes the views, builds scene geometry, and writes per-track selector inputs. Repeat the command to reuse cached intermediates. Choose a fresh work directory if the source images change.

Omitting `--runs` processes all discovered runs. Start with one run to check the setup and estimate storage requirements.

### Prepared inputs

The last line printed by `prepare` gives the path to `inputs.json` inside a cache subdirectory. Keep the manifest and its `selector_inputs/` directory together. For each successful track the manifest references one NPZ file.

| Key | Shape and meaning |
| --- | --- |
| `points` | `[N, 3]` float32 candidate positions in the predicted-eye frame, in metres |
| `features` | `[N, 384]` float16 appearance descriptors in the same order as the points |
| `origin`, `rotation` | Eye origin and vehicle-to-eye rotation. Restore a local row vector `p` as `origin + p @ rotation`. |
| `semantic_valid`, `semantic_support` | Descriptor validity and a bit mask of contributing views for each candidate |

## Predict from prepared inputs

Replace the manifest path with the one printed by `prepare`. For the group 01 example, use the [checkpoint](checkpoints.md#m2gte-selector) trained on groups 02 and 03. Prediction defaults to CPU.

```sh
python -m m2gte.perception predict \
  --manifest /path/to/inputs.json \
  --checkpoint checkpoints/group_01.pt \
  --output ./predictions.json
```

The output is a JSON array. Every row has a frame key, track identifier and status. A successful row includes `candidate_index`, `target_vehicle_m` and `projections_px`. The projections include views with positive camera depth and finite pixel coordinates. Check image bounds separately when counting in-frame predictions. Rows marked `no_person` or `no_candidates` retain their status without a predicted point.

## Implementation guide

Start with [pipeline.py](../m2gte/perception/pipeline.py) for the ordering of stages. The default [parameters](../m2gte/perception/assets/parameters.yaml) set a 20° gaze-cone half-angle and a budget of 2,048 candidates per occupant.

| Component | Source |
| --- | --- |
| Capture reader and calibrated cameras | [data.py](../m2gte/perception/data.py), [camera.py](../m2gte/perception/camera.py) |
| Face detection and multi-view gaze | [person/](../m2gte/perception/person/) |
| Window, foreground and occupant masks | [scene/masks/](../m2gte/perception/scene/masks/) |
| MoGe depth maps and DINOv3 patch grids | [scene/encode.py](../m2gte/perception/scene/encode.py) |
| Depth calibration and matching | [scene/depth/](../m2gte/perception/scene/depth/) |
| Static cabin, frame assembly and ray intersections | [cabin.py](../m2gte/perception/scene/cabin.py), [frame.py](../m2gte/perception/scene/frame.py), [surfaces/](../m2gte/perception/scene/surfaces/) |
| Ray proposals, first hits and descriptor fusion | [candidates/](../m2gte/perception/candidates/) |
| Candidate Transformer and 3D supervision | [model.py](../m2gte/model.py), [losses.py](../m2gte/losses.py) |

Cabin initialization and frame assembly use the same [depth refinement solver](../m2gte/perception/scene/depth/refine.py) with separate correction bounds. The [training objective](../m2gte/losses.py) combines expected risk with geometric cost-aware ranking.
