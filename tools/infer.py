"""Run the READ checkpoint on one RGB image and save its detections as JSON."""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from torchvision.transforms import ToTensor

import GEAR.decoder  # Register the READ decoder.
from engine.core import YAMLConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/test/visdrone_gear_full_20260802.yml"))
    parser.add_argument("--output", type=Path, default=Path("predictions.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    config = YAMLConfig(str(args.config))
    config.yaml_cfg["HGNetv2"]["pretrained"] = False
    model = config.model.to(args.device).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["ema"]["module"])
    postprocess = config.postprocessor.to(args.device).eval()

    target_height, target_width = config.yaml_cfg["eval_spatial_size"]
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    width, height = image.size
    inputs = ToTensor()(image.resize((target_width, target_height), Image.Resampling.BILINEAR))
    inputs = inputs.unsqueeze(0).to(args.device)
    sizes = torch.tensor([[width, height]], device=args.device)

    with torch.inference_mode():
        predictions = postprocess(model(inputs), sizes)[0]
    results = [
        {"category_id": label, "score": score, "bbox_xyxy": box}
        for label, score, box in zip(
            predictions["labels"].tolist(), predictions["scores"].tolist(), predictions["boxes"].tolist()
        )
        if score >= args.threshold
    ]
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()