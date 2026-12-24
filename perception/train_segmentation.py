"""Train and compare two RGB-only brick instance segmentation baselines."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from ultralytics import YOLO
import yaml

from perception.segmentation_metrics import Prediction, instance_masks, summarize


@dataclass(frozen=True)
class View:
    key: str
    template: str
    same_color: bool
    rgb: np.ndarray
    ids: np.ndarray
    boxes: np.ndarray


def read_views(paths):
    views = []
    for path in paths:
        with np.load(path, allow_pickle=False) as sample:
            for i, camera in enumerate(sample["camera_names"]):
                views.append(View(f"{path.stem}-{camera}", str(sample["template"]),
                                  bool(sample["same_color"]), sample["rgb"][i],
                                  sample["instance_ids"][i], sample["boxes_xyxy"][i]))
    return views


def development_split(dataset):
    templates = defaultdict(list)
    for path in sorted((dataset / "development").glob("*.npz")):
        templates[path.stem.rsplit("-", 1)[0]].append(path)
    if not templates or min(map(len, templates.values())) < 2:
        raise ValueError("Generate at least two development scenes per template")
    train, validation = [], []
    for scenes in templates.values():
        count = max(1, len(scenes)//5)
        train.extend(scenes[:-count])
        validation.extend(scenes[-count:])
    return read_views(train), read_views(validation)


def image_tensor(rgb, device):
    return torch.from_numpy(rgb).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255


def targets(view, device):
    boxes = view.boxes[view.boxes[:, 0] >= 0]
    return dict(boxes=torch.as_tensor(boxes, dtype=torch.float32, device=device),
                masks=torch.as_tensor(instance_masks(view.ids), device=device),
                labels=torch.ones(len(boxes), dtype=torch.int64, device=device))


def mask_rcnn(*, pretrained):
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn(weights=weights, weights_backbone=None,
                                 min_size=256, max_size=384, box_score_thresh=.001,
                                 box_detections_per_img=25, box_batch_size_per_image=128,
                                 rpn_pre_nms_top_n_train=800, rpn_pre_nms_top_n_test=500,
                                 rpn_post_nms_top_n_train=250, rpn_post_nms_top_n_test=200,
                                 progress=False)
    if not pretrained:
        # The COCO model uses zero-epsilon frozen statistics. In eval mode
        # stock BatchNorm uses the same saved mean and variance.
        for layer in model.backbone.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eps = 0.
    heads = model.roi_heads
    heads.box_predictor = FastRCNNPredictor(heads.box_predictor.cls_score.in_features, 2)
    heads.mask_predictor = MaskRCNNPredictor(
        heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return model


def train_mask_rcnn(train, output, device, epochs, seed):
    model = mask_rcnn(pretrained=True)
    model.backbone.requires_grad_(False)
    model.to(device).train()
    optimizer = torch.optim.SGD(
        (p for p in model.parameters() if p.requires_grad), lr=.003, momentum=.9,
        weight_decay=.0005)
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        losses = []
        order = rng.permutation(len(train))
        for start in range(0, len(order), 2):
            batch = [train[i] for i in order[start:start+2]]
            loss = sum(model([image_tensor(view.rgb, device) for view in batch],
                             [targets(view, device) for view in batch]).values())
            if not torch.isfinite(loss):
                raise RuntimeError("Mask R-CNN encountered non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Mask R-CNN epoch {epoch+1}/{epochs}: loss {np.mean(losses):.4f}", flush=True)
    torch.save(model.state_dict(), output / "mask-rcnn.pt")
    return model.eval()


def polygon_labels(ids):
    height, width = ids.shape
    rows = []
    for mask in instance_masks(ids):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
        if len(contour) >= 3:
            scaled = contour / np.array([width, height])
            rows.append("0 " + " ".join(f"{value:.6f}" for value in scaled.ravel()))
    return "\n".join(rows)


def train_yolo(train, validation, output, device, epochs, seed, image_size=480):
    dataset = output / "yolo-data"
    for split, views in (("train", train), ("val", validation)):
        images = dataset / "images" / split
        labels = dataset / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for view in views:
            Image.fromarray(view.rgb).save(images / f"{view.key}.png")
            (labels / f"{view.key}.txt").write_text(polygon_labels(view.ids), encoding="utf8")
    config = dataset / "data.yaml"
    config.write_text(yaml.safe_dump(dict(path=str(dataset), train="images/train",
                                         val="images/val", names={0: "brick"})),
                      encoding="utf8")
    model = YOLO("yolo11n-seg.pt")
    model.train(data=str(config), epochs=epochs, imgsz=image_size, batch=4, workers=0,
                device=device.index, seed=seed, deterministic=False, amp=False,
                project=str(output), name="yolo", plots=False, optimizer="AdamW",
                lr0=.001, mosaic=0, mixup=0, copy_paste=0, scale=0, translate=0,
                fliplr=0, hsv_h=0, hsv_s=0, hsv_v=0, overlap_mask=False)
    return YOLO(str(output / "yolo" / "weights" / "last.pt"))


@torch.inference_mode()
def predict(model, method, rgb, device, image_size=480):
    if method == "mask-rcnn":
        result = model([image_tensor(rgb, device)])[0]
        return Prediction(result["masks"][:, 0].cpu().numpy() >= .5,
                          result["scores"].cpu().numpy())
    results = model.predict(rgb[..., ::-1].copy(), imgsz=image_size, device=device.index,
                            conf=.001, max_det=25, retina_masks=True, verbose=False)[0]
    masks = (results.masks.data.cpu().numpy().astype(bool) if results.masks is not None
             else np.empty((0, *rgb.shape[:2]), dtype=bool))
    return Prediction(masks, results.boxes.conf.cpu().numpy())


def overlay(rgb, masks):
    colors = np.array([[255, 89, 94], [70, 190, 245], [255, 190, 60],
                       [159, 235, 100], [201, 120, 250]])
    result = rgb.copy()
    for i, mask in enumerate(masks):
        result[mask] = .48 * result[mask] + .52 * colors[i % len(colors)]
    return Image.fromarray(result)


def preview(path, view, predictions):
    columns = [("RGB", ()), ("Reference", instance_masks(view.ids)),
               *((name, prediction.masks[prediction.scores >= .25])
                 for name, prediction in predictions.items())]
    canvas = Image.new("RGB", (320*len(columns), 272), "#181d25")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    for i, (label, masks) in enumerate(columns):
        draw.text((320*i+8, 6), label, fill="white", font=font)
        canvas.paste(overlay(view.rgb, masks).resize((320, 240)), (320*i, 32))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mask-epochs", type=int, default=6)
    parser.add_argument("--yolo-epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--yolo-only", action="store_true")
    parser.add_argument("--yolo-size", type=int, default=480)
    parser.add_argument("--heldout", type=Path, help="Use an existing frozen held-out directory")
    args = parser.parse_args()
    if min(args.mask_epochs, args.yolo_epochs) < 1 or args.yolo_size < 32 or args.yolo_size % 32:
        parser.error("Use positive epoch counts and a YOLO size divisible by 32")
    output = args.output.resolve()
    train, validation = development_split(args.dataset)
    heldout = read_views(sorted((args.heldout or args.dataset / "heldout").glob("*.npz")))
    if not heldout:
        parser.error("The dataset has no held-out scenes")
    if not torch.cuda.is_available() or not torch.version.hip:
        parser.error("Run this benchmark in the AMD ROCm environment")
    device = torch.device("cuda", torch.cuda.current_device())
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    report = dict(gpu=torch.cuda.get_device_name(device), train_images=len(train),
                  validation_images=len(validation), heldout_images=len(heldout),
                  mask_epochs=args.mask_epochs, yolo_epochs=args.yolo_epochs, yolo_size=args.yolo_size,
                  seed=args.seed, score_cutoff=.25, models={})
    examples = {view.key: (view, {}) for view in heldout
                if view.key in ("bridge-000-overhead", "side-by-side-000-oblique")}
    for method in (("yolo",) if args.yolo_only else ("mask-rcnn", "yolo")):
        model = (train_mask_rcnn(train, output, device, args.mask_epochs, args.seed)
                 if method == "mask-rcnn" else
                 train_yolo(train, validation, output, device, args.yolo_epochs, args.seed,
                            args.yolo_size))
        groups = defaultdict(list)
        for view in heldout:
            prediction = predict(model, method, view.rgb, device, args.yolo_size)
            pair = prediction, instance_masks(view.ids)
            groups["all"].append(pair)
            groups[view.template].append(pair)
            if view.same_color:
                groups["same-color"].append(pair)
                groups[f"{view.template}/same-color"].append(pair)
            if view.key in examples:
                examples[view.key][1][method] = prediction
        report["models"][method] = {group: summarize(pairs) for group, pairs in groups.items()}
        (output / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
        del model
        torch.cuda.empty_cache()
    for key, (view, predictions) in examples.items():
        preview(output / f"{key}.png", view, predictions)


if __name__ == "__main__":
    main()
