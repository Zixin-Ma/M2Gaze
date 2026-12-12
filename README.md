# M2Gaze: Multi-Occupant 3D Gaze Target Estimation Across Cabin and Road Views

[Project page](https://zixin-ma.github.io/m2gaze-project/) · [Abstract](https://zixin-ma.github.io/m2gaze-project/#abstract) · [Dataset](https://zixin-ma.github.io/m2gaze-project/#dataset) · [M2GTE](https://zixin-ma.github.io/m2gaze-project/#method) · [Results](https://zixin-ma.github.io/m2gaze-project/#results)

M2Gaze is a synthetic dataset and benchmark for estimating where drivers and passengers look. Four cabin cameras and six exterior cameras capture the same instant, linking each occupant’s gaze direction to a 3D target and its 2D projections across views.

![Camera placements, ten synchronized views, and distributions of head pose and gaze direction in M2Gaze](assets/dataset.webp)

## Dataset and evaluation

M2Gaze contains **19,800 gaze events** from **24 occupant identities** across **11 target categories**. Targets range from nearby cabin components to distant vehicles and pedestrians. The benchmark evaluates 2D projection and 3D localization on held-out identities.

## M2GTE baseline

M2GTE uses estimated gaze to generate candidate targets on scene surfaces. A learned selector combines 3D geometry and visual features from the views in which each candidate is visible.

![M2GTE architecture with person and scene modules, surface candidates, and a transformer-based selector](assets/method.webp)

## Benchmark results

Mean 2D projection errors are similar for MVGT and M2GTE, while the median relative 3D error falls from 0.435 to 0.197. Lower values indicate smaller errors.

| Method | Mean relative 2D error | Mean relative 3D error | Median relative 3D error |
|:--|--:|--:|--:|
| MVGT | 0.064 | 1.116 | 0.435 |
| M2GTE | **0.061** | **0.837** | **0.197** |
