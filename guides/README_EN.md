# M2Gaze

**Multi-Occupant 3D Gaze Target Estimation Across Cabin and Road Views**

[简体中文](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) · **English**　|　[ModelScope](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) · [Project](https://zixin-ma.github.io/M2Gaze/) · [Abstract](https://zixin-ma.github.io/M2Gaze/#abstract) · [GitHub](https://github.com/Zixin-Ma/M2Gaze) · [Results](https://zixin-ma.github.io/M2Gaze/#results)

M2Gaze is a synthetic dataset for localizing where drivers and passengers look in 3D. It connects faces, binocular gaze directions and target positions to ten synchronized views of the cabin and the road. Each camera has intrinsic and extrinsic calibration.

![Figure 2. Camera layout, synchronized images and angular distributions](https://zixin-ma.github.io/M2Gaze/assets/dataset.webp)

*Figure 2. Camera placement, ten views of the same instant, and the distributions of head pose and gaze direction.*

**60,000 RGB images** · **19,800 gaze events** · **24 identities** · **11 target categories**

[Access](#request-access) · [First sample](#first-sample) · [Full download](#full-download) · [Annotations](#annotations) · [Evaluation](#evaluation) · [Citation and license](#citation-and-license)

## Where to start

The project overview is public. [Request access](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) before downloading any data. Once approved, sign in to ModelScope with the same account to use the HTML and ZIP links below.

| Goal | Resource | Download |
| --- | --- | ---: |
| See the camera layout and annotations | [Project overview](https://zixin-ma.github.io/M2Gaze/#dataset) | None |
| Browse paired views by seat and target | [Offline explorer](#sample-explorer) | [HTML · 5.98 MiB](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/resolve/master/examples/M2Gaze.html?view=false) |
| Read an original frame with Python | [Ten-camera sample](#first-sample) | [ZIP · 34.09 MiB](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/resolve/master/examples/M2Gaze_sample.zip?view=false) |
| Inspect preview events in a table | [Parquet preview](#preview-table) | 4.53 MiB |
| Reproduce the three-fold benchmark | [All three archives](#full-download) | 201.31 GiB |

### One event across views

| Occupant view | Road view |
| --- | --- |
| ![Driver and front passenger with gaze directions](https://zixin-ma.github.io/M2Gaze/assets/cabin.webp) | ![The corresponding 3D targets projected onto the road view](https://zixin-ma.github.io/M2Gaze/assets/road.webp) |

Blue marks the front passenger and orange marks the driver. Each occupant contributes one event per instant. For **10,828 events (54.69%)**, valid observations of both eyes and a valid target projection exist, yet no single camera observes both.

## Request access

Sign in to ModelScope and submit the form on the [ModelScope dataset page](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) in English or Chinese. Once approved, download the files with the same account.

1. **Applicant details**  Enter your full name, institutional email, institution, department, role and research field. Under PI, name your supervisor or project lead. Enter “Self” if you lead the project.
2. **Project plan**  In two or three sentences, describe your question, the views or annotations you plan to use and the expected output. Enter a name or code from each row below. For “Other”, specify the role or use in your plan.
3. **License and privacy**  Review the license before accepting it. Application details are used only for review and follow-up. Please omit access tokens, government ID numbers and confidential project details.

| Field | Options (one per field) |
| --- | --- |
| 5 Role | R1 Undergraduate · R2 Master's student · R3 PhD student · R4 Postdoc · R5 Faculty · R6 Researcher · R7 Engineer · R8 Other |
| 8 Use | U1 Method development · U2 Reproduction · U3 Benchmarking · U4 Thesis or dissertation · U5 Teaching or coursework · U6 Other noncommercial use |

> **Example · R2 Master's student / U4 Thesis**  My thesis examines whether adding road views reduces 3D localization error for driver gaze targets. I will use the ten RGB views, camera calibration and target coordinates to report errors for each of the three identity-disjoint folds.

For command-line downloads, install the ModelScope client and enter the approved account's token at the prompt. Start each section in the same working directory unless indicated otherwise.

```bash
python -m pip install -U modelscope
modelscope login
```

## Sample explorer

[Download the explorer](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/resolve/master/examples/M2Gaze.html?view=false) and open `M2Gaze.html` to browse 36 gaze events. You can also download it from the command line.

```bash
modelscope download McCarthy/M2Gaze examples/M2Gaze.html --repo-type dataset --local-dir M2Gaze_demo
```

Open `M2Gaze_demo/examples/M2Gaze.html` in a browser. The explorer works offline. Filter by seat and target, step through events with the arrow keys, switch languages or hide annotations. A cyan box identifies the occupant. A solid orange ring marks a valid target. A dashed ring shows only the projection of an occluded target.

## First sample

The sample contains the ten original PNGs for frame 1 of `group_01/run_01`, calibration, annotation rows for all four occupants and the reader. Extraction and reading require only Python 3.10+ and its standard library.

If you [download the ZIP in your browser](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/resolve/master/examples/M2Gaze_sample.zip?view=false), save it in `M2Gaze_demo/examples/` and skip the first command.

```bash
modelscope download McCarthy/M2Gaze examples/M2Gaze_sample.zip --repo-type dataset --local-dir M2Gaze_demo
python -m zipfile -e M2Gaze_demo/examples/M2Gaze_sample.zip M2Gaze_sample
cd M2Gaze_sample
python tools/dataset_reader.py group_01/run_01 --camera V1 --seat Driver --limit 1
```

From `M2Gaze_sample`, link the driver's observation in `V1` to the synchronized front view `F`. The example prints the target category and its pixel on the original image.

```python
from pathlib import Path
from tools.dataset_reader import iter_samples

run = Path("group_01/run_01")
views = {
    s["camera_id"]: s
    for s in iter_samples(run, seats={"Driver"}, cameras={"V1", "F"})
    if s["frame_id"] == 1
}
face, road = views["V1"], views["F"]
assert face["sample_key"][:3] == road["sample_key"][:3]
print(road["target_type"])
if road["projection"]["valid"]:
    u, v = road["projection"]["target_supervision_uv_px"]
    print(round(u, 2), round(v, 2))
```

```text
Vehicle
704.11 556.21
```

## Full download

To use the [M2GTE](https://github.com/Zixin-Ma/M2Gaze) default paths, run this section from the parent of the code repository. Keep `M2Gaze_data/` and the repository side by side.

Each ZIP64 archive contains the images and annotations for one identity group, along with the shared documentation and tools. Allow about **404 GiB** to keep both archives and extracted files. Leave the sample folder before starting.

| Archive | Size | Identities | Runs | Images |
| --- | ---: | ---: | ---: | ---: |
| `M2Gaze_group_01.zip` | 66.39 GiB | 8 | 20 | 20,000 |
| `M2Gaze_group_02.zip` | 67.22 GiB | 8 | 20 | 20,000 |
| `M2Gaze_group_03.zip` | 67.71 GiB | 8 | 20 | 20,000 |
| **Total** | **201.31 GiB** | **24** | **60** | **60,000** |

```bash
modelscope download McCarthy/M2Gaze --repo-type dataset --local-dir M2Gaze_download --include "M2Gaze_group_*.zip" ARCHIVE_SHA256SUMS
```

For one group, replace the wildcard pattern with `M2Gaze_group_01.zip`, compare only that archive’s hash with its entry and run only the first extraction command. Pass a specific run directory such as `M2Gaze_data/group_01/run_01` to the reader.

**Verify the archives**  With all three ZIPs downloaded, run the Linux check or compare the hashes printed by PowerShell with the checksum list.

```bash
# Linux
(cd M2Gaze_download && sha256sum -c ARCHIVE_SHA256SUMS)
```

```powershell
# Windows PowerShell
Get-FileHash M2Gaze_download/M2Gaze_group_*.zip -Algorithm SHA256 | Format-List
Get-Content M2Gaze_download/ARCHIVE_SHA256SUMS
```

**Extract and verify**  Extract all groups into the same `M2Gaze_data` folder. The final command checks metadata against the `SHA256SUMS` bundled inside the archives. Append `--all` to check the PNGs as well.

```bash
python -m zipfile -e M2Gaze_download/M2Gaze_group_01.zip M2Gaze_data
python -m zipfile -e M2Gaze_download/M2Gaze_group_02.zip M2Gaze_data
python -m zipfile -e M2Gaze_download/M2Gaze_group_03.zip M2Gaze_data
python M2Gaze_data/tools/verify_release.py M2Gaze_data
```

## Annotations

Each group contains 20 runs of 100 synchronized instants. Each instant has four cabin views (`V1–V4`) and six exterior views (`F`, `FL`, `FR`, `B`, `BL`, `BR`) at 1920 × 1080. The 19,800 events yield 198,000 per-camera projection records.

```text
M2Gaze_data/
├── dataset_manifest.json
├── statistics_summary.json
├── DATASET_SCHEMA_4_1.md
├── SHA256SUMS
├── group_01/
│   └── run_01/
│       ├── manifest.json
│       ├── frames.jsonl
│       ├── gaze_samples.jsonl
│       ├── targets.jsonl
│       ├── projections.jsonl
│       └── images/{camera_id}/{frame_id:06d}.png
├── group_02/
├── group_03/
├── tools/
└── examples/extract_gaze.py
```

| File | Contents | Key within a `run_id` |
| --- | --- | --- |
| `manifest.json` | Occupants, seating, environment, camera calibration | `run_id` |
| `frames.jsonl` | Timestamps, vehicle pose and motion | `frame_id` |
| `gaze_samples.jsonl` | Identity, head pose, eye origins and directions, target ID | `frame_id, seat_id` |
| `targets.jsonl` | Target category and 3D world position | `frame_id, target_id` |
| `projections.jsonl` | Face boxes, five landmarks, target projections and visibility | `frame_id, seat_id, camera_id` |

- **Coordinates**  `position_world_m` is the target position in world coordinates, in meters. Vehicle axes point forward, right and up. Camera axes point right, down and forward. Apply only the rotation to direction vectors. Quaternion order is `xyzw`.
- **Pixel supervision**  `in_frame` indicates image bounds, `visible` indicates an unobstructed view and `valid` indicates usable supervision. Use `target_supervision_uv_px` only for valid targets. An occluded target may still have a geometric `target_projected_uv_px`.
- **Eye visibility**  `--eyes-visible-only` checks both eye landmarks in the selected view. Use `anatomical_side` to map image-ordered 2D landmarks to anatomical 3D landmarks.
- **Target categories**  Join on `target_id` within a frame and read `type`. More than one occupant can look at the same target.

| Context | Labels |
| --- | --- |
| Cabin and occupants | `CenterConsole`, `InstrumentCluster`, `InteriorRearviewMirror`, `SideMirror`, `OccupantFace` |
| Road and surroundings | `CrosswalkConflictZone`, `Landscape`, `Lane`, `Pedestrian`, `TrafficLight`, `Vehicle` |

Files after approval · [Schema](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/DATASET_SCHEMA_4_1.md?status=1) · [Manifest](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/dataset_manifest.json?status=1) · [Quality reports](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/statistics_summary.json?status=1)

### Preview table

The `preview` split is prepared for the [dataset viewer](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/dataPeview). Each row pairs two synchronized views with their camera IDs, the seat, target category, visibility, world coordinates and source frame. To load only the Parquet shards, use the commands below.

```bash
modelscope download McCarthy/M2Gaze --repo-type dataset --local-dir M2Gaze_demo --include "data/preview-*.parquet"
python -m pip install pyarrow
```

```python
import pyarrow.parquet as pq

data = pq.read_table("M2Gaze_demo/data")
print(data.num_rows, data["valid"].to_pylist().count(True))
# 36 34
```

The 36 curated events span all 11 categories, with nine events per seat and twelve per identity group. Of these, 34 have valid target pixels and two illustrate occlusion. The 768 × 432 previews preserve the full field of view. Scale `target_u_px` and `target_v_px` by 0.4 to plot the original 1920 × 1080 coordinates. Use this subset for inspection only. Its samples also appear in the full dataset.

## Evaluation

**The paper uses three identity-disjoint folds.** Each fold trains on two groups of 16 identities in total and tests on the eight identities in the remaining group. Hold out each group once. Keep every frame, view and derived sample from a run in the same partition.

The optional `suggested_split` in `dataset_manifest.json` assigns `group_01`, `group_02` and `group_03` to training, validation and testing respectively. To reproduce the paper, use three folds. See the [installation guide](https://github.com/Zixin-Ma/M2Gaze/blob/main/guides/installation.md) and [M2GTE reproduction instructions](https://github.com/Zixin-Ma/M2Gaze/blob/main/guides/reproduction.md).

### Coverage and limitations

M2Gaze uses Unreal Engine 5.8, City Sample and MetaHuman characters. There are 30 four-person, 18 three-person and 12 two-person runs. Lighting, weather and occupant combinations vary across runs. Use `timestamp_s` for temporal analysis because sampling intervals vary. Held-out identities test generalization within a shared simulation environment. Performance on real roads requires separate validation.

The ranges below describe observed target directions in vehicle coordinates. Positive yaw points right and positive pitch points up.

| Seat ID | Events | Yaw (°) | Pitch (°) |
| --- | ---: | ---: | ---: |
| `Driver` | 6,000 | −46.26 … 75.36 | −24.71 … 14.74 |
| `FrontPassenger` | 4,600 | −43.91 … 42.55 | −21.86 … 8.97 |
| `RearPassengerLeft` | 4,600 | −103.21 … 41.71 | −9.57 … 5.32 |
| `RearPassengerRight` | 4,600 | −90.79 … 78.20 | −8.55 … 5.54 |

After extracting all three groups, export driver labels or recompute the dataset statistics.

```bash
python M2Gaze_data/examples/extract_gaze.py M2Gaze_data --camera V1 --seat Driver --eyes-visible-only --limit 10
python M2Gaze_data/tools/reproduce_dataset_statistics.py M2Gaze_data --output recomputed_statistics.json
```

## Citation and license

> Zixin Ma (2026). *M2Gaze Dataset*. Release `public_release_cleanup_v1_20261005`. [ModelScope](https://www.modelscope.cn/datasets/McCarthy/M2Gaze).

The original annotations, documentation, database arrangement and supplied Python reader and examples are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). For noncommercial use, credit the author, link to the license and indicate changes. See [LICENSE.md](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/LICENSE.md?status=1) for third-party assets and trademarks.

[Machine-readable citation](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/CITATION.cff?status=1) · [Report a dataset issue](https://github.com/Zixin-Ma/M2Gaze/issues)
