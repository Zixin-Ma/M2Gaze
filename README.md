<h1 align="center">M2Gaze: Multi-Occupant 3D Gaze Target Estimation Across Cabin and Road Views</h1>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.20092"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="M2Gaze paper on arXiv (PDF)"></a>
  <a href="https://zixin-ma.github.io/M2Gaze/"><img src="https://img.shields.io/badge/Project%20Page-007ec6" alt="Project page"></a>
  <a href="https://www.modelscope.cn/datasets/McCarthy/M2Gaze"><img src="https://img.shields.io/badge/ModelScope-Dataset-e6b800" alt="M2Gaze dataset on ModelScope"></a>
  <a href="https://creativecommons.org/licenses/by-nc/4.0/"><img src="https://img.shields.io/badge/Dataset%20License-CC%20BY--NC%204.0-7cb719" alt="Dataset license — CC BY-NC 4.0"></a>
</p>

<p align="center">
  <img src="assets/dataset.webp" width="90%" alt="M2Gaze camera layout, ten synchronized images, and distributions of head pose and gaze direction"><br>
  <em>M2Gaze pairs ten synchronized cabin and road views with 3D gaze targets for each occupant.</em>
</p>

## Installation

Follow the [installation guide](guides/installation.md) to set up CUDA and download the backbone weights.

## Data Preparation

Request access to [M2Gaze](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) and follow the download guide in [English](guides/data-usage.md#full-download) or [简体中文](guides/data-usage.zh-CN.md#完整下载). Extract all three groups into a single directory next to the repository.

```text
../M2Gaze_data/
├── group_01/
├── group_02/
└── group_03/
```

From the repository root, [prepare the 3D candidates and visual features](guides/reproduction.md#prepare-captures) once.

```bash
python prepare.py
```

## Training

Train M2GTE from scratch on [all three folds](guides/reproduction.md#train-and-evaluate).

```bash
python train.py
```

## Evaluation

Evaluate each trained selector on its held-out group.

```bash
python evaluate.py --checkpoints checkpoints
```

[Metrics and output files](guides/reproduction.md#reading-the-results) · [Single-capture inference](guides/inference.md)

## Citation

If you use M2Gaze or M2GTE in your research, please cite our [paper](https://arxiv.org/pdf/2612.20092) ([arXiv:2612.20092](https://arxiv.org/abs/2612.20092)).

<details>
<summary>BibTeX</summary>

```bibtex
@misc{ma2026m2gazemultioccupant3dgaze,
  title         = {{M2Gaze}: Multi-Occupant {3D} Gaze Target Estimation Across Cabin and Road Views},
  author        = {Zixin Ma and Chengqing Bu and Mengxue Qu and Yan Fang and
                   Yuyao Huang and Shijun Li and Yixin Yang and
                   Yao Zhao and Yunchao Wei},
  year          = {2026},
  eprint        = {2612.20092},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.20092}
}
```

</details>

## TODO

- [ ] Release pretrained M2GTE checkpoints for all three folds after paper acceptance.
