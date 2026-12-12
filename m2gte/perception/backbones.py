"""Load frozen UniGaze, MoGe-3 and DINOv3 backbones and prepare RGB tensors."""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from m2gte.perception.batching import image_batch


def read_image(path, camera=None, max_side=None):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    if camera is not None and np.any(camera.dist):
        image = cv2.undistort(image, camera.K, camera.dist)
    if max_side and max(image.shape[:2]) > max_side:
        scale = max_side / max(image.shape[:2])
        image = cv2.resize(
            image,
            (round(image.shape[1] * scale), round(image.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return image


def load_sam_predictor(weights, device):
    """Create the frozen image predictor used by the cabin mask stages."""
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        str(weights),
        device=device,
        apply_postprocessing=False,
    )
    return SAM2ImagePredictor(model)


class UniGaze:
    def __init__(self, repo, weights, model_name="unigaze_h14_joint", device="cpu"):
        repo = Path(repo)
        sys.path.insert(0, str(repo / "unigaze_easy" / "src"))
        sys.path.insert(1, str(repo / "unigaze"))
        from unigaze.loader import build_unigaze_model

        self.device = torch.device(device)
        self.batch_size = 4
        self.model = build_unigaze_model(model_name)
        self.model.load_unigaze_weights(str(weights))
        self.model.eval()
        self.model.requires_grad_(False)
        if self.device.type == "cuda":
            self.model = self.model.half()
        self.model.to(device)

    @torch.inference_mode()
    def predict_normalized(self, crops):
        """Predict normalized gaze angles for RGB face crops."""
        if not len(crops):
            return np.empty((0, 2), np.float32)
        result = []
        batch = self.batch_size
        for start in range(0, len(crops), batch):
            tensor = image_batch(crops[start : start + batch], str(self.device), True)
            tensor = tensor.to(next(self.model.parameters()).dtype)
            result.append(self.model(tensor)["pred_gaze"].float().cpu().numpy())
        return np.concatenate(result)


class MoGe3:
    def __init__(self, repo, weights, device="cpu", num_tokens=1200, refine_steps=3):
        if torch.device(device).type == "cpu" and refine_steps > 0:
            raise ValueError("MoGe-3 sparse refinement requires a CUDA device")
        sys.path.insert(0, str(repo))
        from moge.model.v3 import MoGeModel

        self.device = torch.device(device)
        self.model = MoGeModel.from_pretrained(str(weights)).eval().to(device)
        self.model.requires_grad_(False)
        self.num_tokens, self.refine_steps = num_tokens, refine_steps


class DinoV3:
    """Frozen DINOv3 patch encoder loaded from a local timm checkpoint."""

    def __init__(self, weights, device="cpu"):
        import timm
        from safetensors.torch import load_file

        self.device = torch.device(device)
        self.model = timm.create_model(
            "vit_small_patch16_dinov3.lvd1689m",
            pretrained=False,
            num_classes=0,
            dynamic_img_size=True,
        )
        self.model.load_state_dict(load_file(str(weights)), strict=True)
        # Match the precision of the RoPE periods in the DINOv3 model.
        self.model.rope.periods = self.model.rope.periods.to(torch.bfloat16).to(
            torch.float32
        )
        self.model.eval().to(device).requires_grad_(False)
