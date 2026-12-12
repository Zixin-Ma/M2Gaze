<h1 align="center">M2Gaze: Multi-Occupant 3D Gaze Target Estimation Across Cabin and Road Views</h1>

<p align="center">
  <a href="https://zixin-ma.github.io/m2gaze-project/#abstract"><img src="https://img.shields.io/badge/Paper-Abstract-b31b1b" alt="Paper abstract"></a>
  <a href="https://zixin-ma.github.io/m2gaze-project/"><img src="https://img.shields.io/badge/Project%20Page-007ec6" alt="Project page"></a>
  <a href="https://www.modelscope.cn/datasets/McCarthy/M2Gaze"><img src="https://img.shields.io/badge/ModelScope-Dataset-e6b800" alt="M2Gaze dataset on ModelScope"></a>
  <a href="https://creativecommons.org/licenses/by-nc/4.0/"><img src="https://img.shields.io/badge/Dataset%20License-CC%20BY--NC%204.0-7cb719" alt="Dataset license — CC BY-NC 4.0"></a>
</p>

<p align="center">
  <img src="assets/dataset.webp" width="90%" alt="M2Gaze camera layout, ten synchronized images, and distributions of head pose and gaze direction"><br>
  <em>M2Gaze pairs ten synchronized cabin and road views with 3D gaze targets for each occupant.</em>
</p>

## Dataset and evaluation

[M2Gaze](https://zixin-ma.github.io/m2gaze-project/#dataset) is a synthetic dataset and benchmark for estimating where drivers and passengers look. Four cabin cameras and six exterior cameras capture the same instant, linking each occupant’s gaze direction to a 3D target and its 2D projections across views.

The dataset contains **19,800 gaze events** from **24 occupant identities** across **11 target categories**. Targets range from nearby cabin components to distant vehicles and pedestrians. The benchmark evaluates 2D projection and 3D localization on held-out identities.

[Request dataset access on ModelScope](https://www.modelscope.cn/datasets/McCarthy/M2Gaze).

## M2GTE baseline

[M2GTE](https://zixin-ma.github.io/m2gaze-project/#method) uses estimated gaze to generate candidate targets on scene surfaces. A learned selector combines 3D geometry and visual features from the views in which each candidate is visible.

![M2GTE architecture with person and scene modules, surface candidates, and a transformer-based selector](assets/method.webp)

## Benchmark results

Mean 2D projection errors are similar for MVGT and M2GTE, while the median relative 3D error falls from 0.435 to 0.197. Lower values indicate smaller errors.

| Method | Mean relative 2D error | Mean relative 3D error | Median relative 3D error |
|:--|--:|--:|--:|
| MVGT | 0.064 | 1.116 | 0.435 |
| M2GTE | **0.061** | **0.837** | **0.197** |

[View the full benchmark results](https://zixin-ma.github.io/m2gaze-project/#results).
