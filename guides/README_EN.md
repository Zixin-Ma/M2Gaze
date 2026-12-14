# M2Gaze: Multi-Occupant 3D Gaze Target Estimation Across Cabin and Road Views

[简体中文](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) · **English**　|　[Project](https://zixin-ma.github.io/M2Gaze/) · [Abstract](https://zixin-ma.github.io/M2Gaze/#abstract) · [Code](https://github.com/Zixin-Ma/M2Gaze) · [User guide](https://github.com/Zixin-Ma/M2Gaze/blob/main/guides/data-usage.md)

M2Gaze is a synthetic dataset for estimating where drivers and passengers look in 3D. Given **four cabin views, six exterior views and camera calibration**, the task is to predict a 3D point for each occupant. Targets range from the instrument cluster and other occupants to pedestrians and vehicles on the road.

The dataset covers **24 identities, 6,000 synchronized instants, 60,000 RGB images and 19,800 gaze events**. One event pairs one occupant with one instant. With four people in the car, the ten cameras produce ten images and the annotations describe four events.

![M2Gaze camera layout, ten synchronized views, and distributions of head pose and gaze direction](https://zixin-ma.github.io/M2Gaze/assets/dataset.webp)

*Figure 2 from the paper. From left to right, the camera layout, ten images captured at the same instant, and the distributions of head pose and gaze direction for normalized face samples.*

## Cross-view annotations

| Cabin camera `V1` | Forward camera `F` |
| --- | --- |
| ![Binocular gaze directions of the driver and front passenger](https://zixin-ma.github.io/M2Gaze/assets/cabin.webp) | ![The two occupants’ 3D gaze targets projected onto the road view](https://zixin-ma.github.io/M2Gaze/assets/road.webp) |

The arrows on the left show the direction of each eye. The matching markers on the right show where each 3D target projects onto the road view. Orange identifies the driver and blue the front passenger.

In **10,828 events (54.69%)**, at least one camera sees both eyes and at least one camera sees the target, but no single camera sees both eyes and the target together.

| Level | Annotations | File |
| --- | --- | --- |
| Run | Identities, seats, camera intrinsics and extrinsics | `manifest.json` |
| Instant | Timestamp, vehicle pose and motion | `frames.jsonl` |
| Occupant | Head pose, origins and directions of both eyes, target ID | `gaze_samples.jsonl` |
| Target | One of 11 categories and a 3D point in world coordinates (m) | `targets.jsonl` |
| View | Face box, five landmarks, target pixel and visibility | `projections.jsonl` |

Join views on `(run_id, frame_id, seat_id)`. Each event has ten projection records. Only views with `valid = true` provide a target pixel for supervision. See the [annotation format and coordinate systems](https://github.com/Zixin-Ma/M2Gaze/blob/main/guides/data-usage.md#annotations).

## Access and downloads

[Request access on ModelScope](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) with your institutional email, affiliation, intended use and research plan. For role and use, enter a description or a [code from the application guide](https://github.com/Zixin-Ma/M2Gaze/blob/main/guides/data-usage.md#request-access). Once approved, sign in with the same account to download the files.

| Resource | Contents | Size |
| --- | --- | ---: |
| [Online preview](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/dataPeview) · [Offline explorer](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/resolve/master/examples/M2Gaze.html?view=false) | 36 events covering all four seats and 11 target categories | 5.98 MiB (HTML) |
| [Ten-camera sample](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/resolve/master/examples/M2Gaze_sample.zip?view=false) | Ten original PNGs, annotations for four occupants, calibration and a Python reader | 34.09 MiB |
| [Full download and verification](https://github.com/Zixin-Ma/M2Gaze/blob/main/guides/data-usage.md#full-download) | Three archives, each with 8 identities, 20 runs and 20,000 images | 201.31 GiB |

## Read a sample

Extract the ten-camera sample into an empty directory. Run the following code from the directory containing `tools/` and `group_01/`. The reader uses only the Python 3.10+ standard library.

```python
from pathlib import Path
from tools.dataset_reader import iter_samples

run = Path("group_01/run_01")
rows = iter_samples(run, seats={"Driver"}, cameras={"V1", "F"})
views = {s["camera_id"]: s for s in rows if s["frame_id"] == 1}
face, road = views["V1"], views["F"]
assert face["sample_key"][:3] == road["sample_key"][:3]
assert face["projection"]["face_bbox_valid"] and road["projection"]["valid"]
u, v = road["projection"]["target_supervision_uv_px"]
print(road["target_type"], round(u, 2), round(v, 2))
```

```text
Vehicle 704.11 556.21
```

In frame 1, `V1` captures the driver's face. The driver looks at a vehicle that projects to **(704.11, 556.21)** in the original 1920 × 1080 image from `F`.

## Evaluation

The paper uses three identity-disjoint folds. Each fold trains on 16 identities from two groups and tests on 6,600 events from the remaining eight identities. Hold out each group once. Keep all instants, views and derived samples from a run together. The manifest also provides a separate fixed split under `suggested_split`.

The benchmark reports 2D projection error, 3D localization error and output rates. Inference uses synchronized images and calibration. Ground-truth eye geometry and targets are reserved for supervision and evaluation. [Results](https://zixin-ma.github.io/M2Gaze/#results) · [Reproduction guide](https://github.com/Zixin-Ma/M2Gaze/blob/main/guides/reproduction.md)

**Scope**　M2Gaze uses Unreal Engine 5.8, City Sample and MetaHuman. The folds test generalization to new identities in the same simulated environment. Performance on real roads requires separate validation.

## Citation and license

```bibtex
@misc{ma2026m2gaze,
  author = {Ma, Zixin},
  title  = {{M2Gaze} Dataset},
  year   = {2026},
  url    = {https://www.modelscope.cn/datasets/McCarthy/M2Gaze},
  note   = {Release public\_release\_cleanup\_v1\_20261005}
}
```

The original annotations, documentation, database arrangement and supplied Python reader and examples are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). For noncommercial use, credit the author, link to the license and indicate any changes.

[Citation file](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/CITATION.cff?status=1) · [License and third-party credits](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/LICENSE.md?status=1) · [Report a data issue](https://github.com/Zixin-Ma/M2Gaze/issues)
