[M2Gaze](../README.md) / Model weights

# Model weights

This release includes the three trained [selector checkpoints](#m2gte-selector). RGB preparation additionally requires five frozen perception models. Obtain them with [the download helper](installation.md#download-and-check-weights) or manually from the sources below. Follow the upstream usage terms.

## Frozen perception models

Create a weights directory, for example `../weights/`. Save the five files under the exact names in the last column. Two of the downloaded files need renaming.

| Stage | Source and upstream file | Filename in `--weights` |
| --- | --- | --- |
| Gaze | [UniGaze H/14 Joint](https://huggingface.co/UniGaze/UniGaze-models/tree/main) · `unigaze_h14_joint.safetensors` | `unigaze_h14_joint.safetensors` |
| Depth | [MoGe-3 ViT-L](https://huggingface.co/microsoft/moge-3-vitl/tree/main) · `model.pt` | `moge_model.pt` |
| Appearance | [DINOv3 ViT-S/16, timm](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/tree/main) · `model.safetensors` | `dino_model.safetensors` |
| Masks | [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/main) · `sam2.1_hiera_tiny.pt` | `sam2.1_hiera_tiny.pt` |
| Correspondences | [Kornia LoFTR, updated indoor](https://huggingface.co/kornia/loftr/tree/main) · `loftr_indoor_ds_new.ckpt` | `loftr_indoor_ds_new.ckpt` |

[Face Alignment](https://github.com/1adrianb/face-alignment) loads its S3FD and FAN weights separately. Ensure those resources are available before running offline.

## Source checkouts

The example paths in [RGB preparation](inference.md#prepare-one-capture) assume the following layout. Preserve the relative paths within the upstream repositories.

| Argument | Source | Files and directories used by M2GTE |
| --- | --- | --- |
| `--unigaze-repo ../UniGaze` | [UniGaze](https://github.com/ut-vision/UniGaze) | `unigaze_easy/src/unigaze/`, `unigaze/data/face_model.txt`, `unigaze/gazelib/gaze/normalize.py`, `unigaze/gazelib/label_transform.py` and `unigaze/predict_gaze_video.py` |
| `--moge-repo ../MoGe` | [MoGe](https://github.com/microsoft/MoGe) | `moge/model/v3.py` and its dependencies |

Install [SAM 2.1](https://github.com/facebookresearch/sam2) in the scene environment. See [installation](installation.md#rgb-preparation) for the two Python environments.

## Verify local files

From the repository root, check the size and SHA-256 digest of each of the five files and the UniGaze face template against the [reference manifest](../m2gte/perception/assets/backbone_checksums.json).

```sh
python tools/check_backbones.py --weights ../weights --unigaze-repo ../UniGaze
```

The checker reads local files in chunks and exits with a nonzero status if anything is missing or differs from the reference. It does not download or modify files.

## M2GTE selector

The [pretrained directory](../pretrained/) contains `group_01.pt`, `group_02.pt` and `group_03.pt`. Each file is named for its held-out group and contains the original epoch-30 model parameters, model options, seed, epoch and held-out group. Optimizer state and machine-specific paths have been removed. The standalone `predict` command reads two entries.

- `model_options` contains the [CandidateTransformer](../m2gte/model.py) constructor arguments. The optional `position_encoding` defaults to `direction_log_balanced`.
- `model` contains the corresponding PyTorch state dictionary. The loader checks all parameter names and shapes.

Use `python evaluate.py` for automatic fold selection. To score an individual capture with the standalone [predict command](inference.md#predict-from-prepared-inputs), select the checkpoint named for that capture’s group.
