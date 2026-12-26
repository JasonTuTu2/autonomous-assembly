"""Draw a live editor scan's RGB inputs, YOLO masks, and layout decision."""
import argparse
from pathlib import Path
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from ultralytics import YOLO

from perception.camera import Camera
from perception.evaluate_layout import yolo_detector
from perception.instance_layout import combine_views, recover_three_views, recover_with_proposals
from perception.silhouette import recover_silhouette
from perception.train_segmentation import overlay


def preview(directory):
    with np.load(directory / "capture.npz", allow_pickle=False) as data:
        rgb = data["rgb"]
        cameras = [Camera(str(name), rgb.shape[2], rgb.shape[1], focal, center, axes)
                   for name, focal, center, axes in zip(
                       data["camera_names"], data["focal_px"], data["camera_center_m"],
                       data["camera_axes_in_plate"], strict=True)]
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Open the demo with the configured ROCm WSL environment")
    device = torch.device("cuda", torch.cuda.current_device())
    model = YOLO("builds/vision-yolo-640/yolo/weights/last.pt")
    recover = recover_three_views if len(cameras) == 3 else recover_with_proposals
    detect = yolo_detector(model, device, size=640, proposals=True)
    proposals = [detect(image) for image in rgb]
    try:
        try:
            target, _ = recover(cameras, proposals)
        except ValueError:
            try:
                secondary_path = Path("builds/vision-yolo-expanded/yolo/weights/last.pt")
                if not secondary_path.is_file():
                    raise
                secondary = yolo_detector(YOLO(str(secondary_path)), device, size=480, proposals=True)
                proposals = combine_views(proposals, [secondary(image) for image in rgb])
                target, _ = recover(cameras, proposals)
            except ValueError:
                stack_path = Path("builds/vision-yolo-stacks/yolo/weights/last.pt")
                if not stack_path.is_file():
                    raise
                stack = yolo_detector(YOLO(str(stack_path)), device, size=640, proposals=True)
                proposals = [stack(image) for image in rgb]
                try:
                    target, _ = recover(cameras, proposals)
                except ValueError:
                    occlusion_path = Path("builds/vision-yolo-occlusion-v2/yolo/weights/last.pt")
                    if not occlusion_path.is_file():
                        raise
                    detect_occlusion = yolo_detector(YOLO(str(occlusion_path)), device, size=640,
                                                     proposals=True)
                    proposals = [detect_occlusion(image) for image in rgb]
                    target, _ = recover(cameras, proposals)
    except ValueError as exc:
        target = None
        detail = str(exc)
    try:
        geometric = recover_silhouette(cameras, rgb)
    except ValueError:
        pass
    else:
        if target is None:
            target = geometric
        elif target != geometric:
            target = None
            detail = "Instance masks and colored silhouettes disagree"
    if target is not None:
        status = f"Recovered {len(target.bricks)} brick(s)"
        detail = " | ".join(f"({b.x}, {b.y})  layer {b.layer}  yaw {b.yaw}°" for b in target.bricks)
        (directory / "target.json").write_text(target.dumps()+"\n", encoding="utf8")
    else:
        status = "Layout withheld"
    canvas = Image.new("RGB", (16+488*len(cameras), 862), "#151b25")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=24)
    body = ImageFont.load_default(size=17)
    draw.text((16, 12), status, fill="white", font=title)
    draw.multiline_text((16, 47), textwrap.fill(detail, width=95), fill="#dfe8f5", font=body)
    for i, (camera, image, view) in enumerate(zip(cameras, rgb, proposals, strict=True)):
        x = 16 + i*488
        yolo = view.fused
        selected = yolo.scores >= .25
        draw.text((x, 98), camera.name.title()+" RGB", fill="white", font=body)
        canvas.paste(Image.fromarray(image).resize((472, 354)), (x, 123))
        label = f"YOLO proposals ≥ 0.25: {selected.sum()}"
        draw.text((x, 480), label, fill="white", font=body)
        canvas.paste(overlay(image, yolo.masks[selected]).resize((472, 354)), (x, 505))
    canvas.save(directory / "preview.png")
    print(f"{status}. {detail}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    preview(parser.parse_args().directory)


if __name__ == "__main__":
    main()
