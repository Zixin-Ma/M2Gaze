<div align="center">

<h1>M2Gaze: Multi-Occupant 3D Gaze Target Estimation Across Cabin and Road Views</h1>

<a href="https://zixin-ma.github.io/M2Gaze/"><img src="https://img.shields.io/badge/Project%20Page-007ec6" alt="Project page"></a>
<a href="https://www.modelscope.cn/datasets/McCarthy/M2Gaze"><img src="https://img.shields.io/badge/ModelScope-Dataset-e6b800" alt="M2Gaze on ModelScope"></a>
<a href="pretrained/"><img src="https://img.shields.io/badge/M2GTE-Weights-367046" alt="Pretrained M2GTE"></a>

</div>

## Installation

Follow the [installation guide](guides/installation.md) to set up CUDA and download the backbone weights.

## Data Preparation

Extract all three [M2Gaze](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) groups into [`../M2Gaze_data/`](guides/dataset.md). Run once to generate 3D candidates and visual features from RGB images.

```bash
python prepare.py
```

## Evaluation

Evaluate the [pretrained M2GTE selectors](guides/checkpoints.md#m2gte-selector) on their held-out groups.

```bash
python evaluate.py
```

## Training

Train M2GTE from scratch on [all three folds](guides/reproduction.md#train-and-evaluate), then evaluate the resulting checkpoints.

```bash
python train.py
python evaluate.py --checkpoints checkpoints
```
