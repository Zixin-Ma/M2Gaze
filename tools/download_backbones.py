"""Fetch the five frozen perception checkpoints at published, verified revisions."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import json

from check_backbones import MANIFEST, verify


SOURCES = {
    "unigaze_h14_joint.safetensors": (
        "UniGaze/UniGaze-models", "unigaze_h14_joint.safetensors",
        "d3f8335cd4b7d249adbc32389986ce49b52f6f72"),
    "moge_model.pt": (
        "microsoft/moge-3-vitl", "model.pt",
        "cad1078e31a8f138e2d36af43f456832294eb814"),
    "dino_model.safetensors": (
        "timm/vit_small_patch16_dinov3.lvd1689m", "model.safetensors",
        "3bf4720a82ec2066db88137180ff1f83a675cef0"),
    "sam2.1_hiera_tiny.pt": (
        "facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt",
        "de431c4043854a71d8101e17995dfe596bf101a5"),
    "loftr_indoor_ds_new.ckpt": (
        "kornia/loftr", "loftr_indoor_ds_new.ckpt",
        "0fb3b456cf176746709c38fa9cf80695a1c82dac"),
}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("../weights"))
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download

    args.weights.mkdir(parents=True, exist_ok=True)
    reference = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, (repo, file, revision) in SOURCES.items():
        dest = args.weights / name
        if not dest.exists():
            src = hf_hub_download(repo_id=repo, filename=file, revision=revision)
            tmp = dest.with_suffix(dest.suffix + ".part")
            shutil.copyfile(src, tmp)
            status = verify(tmp, reference[name])
            if status != "OK":
                raise ValueError(f"{name} {status}. Check the upstream file.")
            tmp.replace(dest)
        else:
            status = verify(dest, reference[name])
            if status != "OK":
                raise ValueError(f"{dest} {status}. Select a fresh --weights directory.")
        print(f"OK  {dest}")


if __name__ == "__main__":
    main()
