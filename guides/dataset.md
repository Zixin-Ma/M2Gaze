[M2Gaze](../README.md) / Data paths

# Data paths

See the [ModelScope README](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) for access, download and extraction instructions.

By default, `prepare.py`, `train.py` and `evaluate.py` look for `group_01/`, `group_02/` and `group_03/` directly under `../M2Gaze_data/`. If you store them elsewhere, pass the same `--data-root` to all three commands.

For [scoring saved predictions](reproduction.md#recompute-the-published-metrics), `--data-root` can also point to the folder containing the three ZIPs.
