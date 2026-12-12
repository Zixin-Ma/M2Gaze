[M2Gaze](../README.md) / Environment

# Environment setup

Run the commands from the repository root on Linux with CUDA and a C++17 compiler. The scene and gaze models require separate Python environments because they use different versions of `timm`.

## RGB preparation

Create the scene environment from the repository root.

```bash
conda create -n m2gaze python=3.11 -y
conda activate m2gaze
```

Create the gaze environment with the same Python version. Install matching CUDA builds of PyTorch and torchvision in each environment. The example below uses CUDA 12.8. Select a different compatible build using the [PyTorch installer](https://pytorch.org/get-started/locally/) if needed.

```bash
python -m venv .venv-gaze
for py in python .venv-gaze/bin/python; do
  "$py" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
  "$py" -c "import torch; print(torch.__version__); assert torch.cuda.is_available()"
done
g++ --version
nvcc --version
```

The [ray caster](../m2gte/perception/scene/surfaces/native/depth_cast.cpp) builds on first use. Set `CXX` to another compatible compiler if needed. Use a CUDA toolkit compatible with your PyTorch build for upstream extensions.

### Scene environment

Clone the following projects next to this repository. If you already have a checkout, use its path in the installation commands and in the [preparation options](reproduction.md#prepare-captures).

```bash
git clone https://github.com/ut-vision/UniGaze.git ../UniGaze
git clone https://github.com/microsoft/MoGe.git ../MoGe
git clone https://github.com/facebookresearch/sam2.git ../sam2
python -m pip install -r requirements.txt face-alignment==1.5.0 \
  "kornia>=0.8,<0.9" open3d==0.19.0 safetensors timm==1.0.30 huggingface-hub
python -m pip install -e ../MoGe -e ../sam2
```

See [MoGe-3](https://github.com/microsoft/MoGe) and [SAM 2.1](https://github.com/facebookresearch/sam2) for platform-specific build requirements.

### UniGaze environment

```bash
.venv-gaze/bin/python -m pip install -r requirements.txt huggingface-hub safetensors timm==0.3.2
```

Keep the scene environment active. `prepare.py` starts the gaze interpreter for you.

### Download and check weights

Read the [model sources and terms](checkpoints.md). The helper fetches five files from fixed upstream revisions using the Hugging Face Hub client. It checks the original hashes before installing the files under `../weights/`. Allow space for both the Hub cache and the local copies. If you prefer manual downloads, skip the first command.

```bash
python tools/download_backbones.py
python tools/check_backbones.py --weights ../weights --unigaze-repo ../UniGaze
```

[Face Alignment](https://github.com/1adrianb/face-alignment) fetches its own S3FD and FAN weights. The first run may require network access.

### Run the unit tests

```bash
python -m unittest discover -s tests -v
```

Next, [prepare the dataset](../README.md#data-preparation). To test a single capture first, see [Prepare captures](reproduction.md#prepare-captures).
