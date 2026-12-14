[M2Gaze](../README.md) / Installation

# Installation

Use Linux with an NVIDIA GPU, the CUDA toolkit, a C++17 compiler, Git and Conda. Run all commands from the repository root in Bash.

## RGB preparation

The scene and UniGaze models require different versions of `timm`. Keep the `m2gaze` environment active. The preparation script starts `.venv-gaze` automatically.

```bash
conda create -n m2gaze python=3.11 -y
conda activate m2gaze
python -m venv .venv-gaze
g++ --version
nvcc --version
```

Install matching PyTorch builds in both environments. This example uses CUDA 12.8. For other CUDA versions, see the [PyTorch installer](https://pytorch.org/get-started/locally/).

```bash
for py in python .venv-gaze/bin/python; do
  "$py" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
  "$py" -c "import torch; print(torch.__version__); assert torch.cuda.is_available()"
done
```

## Model dependencies

Clone the upstream repositories alongside M2Gaze. Skip any clones you already have at these paths.

```bash
git clone https://github.com/ut-vision/UniGaze.git ../UniGaze
git clone https://github.com/microsoft/MoGe.git ../MoGe
git clone https://github.com/facebookresearch/sam2.git ../sam2

python -m pip install -r requirements.txt face-alignment==1.5.0 \
  "kornia>=0.8,<0.9" open3d==0.19.0 safetensors timm==1.0.30 huggingface-hub
python -m pip install -e ../MoGe -e ../sam2
.venv-gaze/bin/python -m pip install -r requirements.txt huggingface-hub safetensors timm==0.3.2
```

The [ray caster](../m2gte/perception/scene/surfaces/native/depth_cast.cpp) compiles on first use. Set `CXX` if you need a different C++17 compiler.

## Download and check weights

Download the five frozen backbones to `../weights/` and verify their [checksums](../m2gte/perception/assets/backbone_checksums.json). The M2GTE selector weights are produced by [training](reproduction.md#train-and-evaluate).

```bash
python tools/download_backbones.py
python tools/check_backbones.py --weights ../weights --unigaze-repo ../UniGaze
```

For manual installation, follow the upstream terms, save the files under the names below and run the second command.

| Stage | Source and upstream file | Filename in `--weights` |
| --- | --- | --- |
| Gaze | [UniGaze H/14 Joint](https://huggingface.co/UniGaze/UniGaze-models/tree/main) · `unigaze_h14_joint.safetensors` | `unigaze_h14_joint.safetensors` |
| Depth | [MoGe-3 ViT-L](https://huggingface.co/microsoft/moge-3-vitl/tree/main) · `model.pt` | `moge_model.pt` |
| Appearance | [DINOv3 ViT-S/16, timm](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/tree/main) · `model.safetensors` | `dino_model.safetensors` |
| Masks | [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/main) · `sam2.1_hiera_tiny.pt` | `sam2.1_hiera_tiny.pt` |
| Correspondences | [Kornia LoFTR, updated indoor](https://huggingface.co/kornia/loftr/tree/main) · `loftr_indoor_ds_new.ckpt` | `loftr_indoor_ds_new.ckpt` |

[Face Alignment](https://github.com/1adrianb/face-alignment) downloads S3FD and FAN weights separately on first use.

## Verify the installation

```bash
python -m unittest discover -s tests -v
```

Next, [download the dataset](../README.md#data-preparation) and [prepare one capture](reproduction.md#prepare-captures) to check the RGB pipeline.
