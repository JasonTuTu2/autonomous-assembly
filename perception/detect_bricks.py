"""Detect bricks in one RGB image using a trained Phase 4 checkpoint."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

from perception.train_segmentation import mask_rcnn, overlay, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path, help="Output image with visible masks")
    parser.add_argument("--model", choices=("mask-rcnn", "yolo"), default="yolo")
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--yolo-size", type=int, default=480)
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("Confidence must be between zero and one")
    if args.yolo_size < 32 or args.yolo_size % 32:
        parser.error("Use a YOLO size divisible by 32")
    if not torch.cuda.is_available() or not torch.version.hip:
        parser.error("Run detection in the AMD ROCm environment")
    device = torch.device("cuda", torch.cuda.current_device())
    if args.model == "mask-rcnn":
        model = mask_rcnn(pretrained=False)
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        model.to(device).eval()
    else:
        model = YOLO(str(args.weights))
    with Image.open(args.image) as source:
        rgb = np.array(source.convert("RGB"))
    prediction = predict(model, args.model, rgb, device, args.yolo_size)
    selected = prediction.scores >= args.confidence
    overlay(rgb, prediction.masks[selected]).save(args.output)
    print(f"Detected {selected.sum()} brick instances")
    for score in prediction.scores[selected]:
        print(f"  confidence {score:.3f}")


if __name__ == "__main__":
    main()
