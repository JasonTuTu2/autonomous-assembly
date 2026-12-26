"""Evaluate two-view recovery with reference masks and a trained YOLO detector."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.camera import Camera
from perception.instance_layout import (ViewProposals, combine_views, merge_detections, recover_instances,
                                        recover_scored, recover_three_views, recover_with_proposals)
from perception.segmentation_metrics import instance_masks
from perception.silhouette import recover_silhouette
from planning.structure import Target


def evaluate(paths, detector=None, *, scored=False, proposals=False, third=False,
             secondary=None, fallback=None, additional=None, silhouette=False):
    results = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as scene:
            count = 3 if third else 2
            rgb = scene["rgb"][:count]
            if len(rgb) != count:
                raise ValueError(f"{path.name} does not contain {count} camera views")
            cameras = [Camera(str(name), rgb.shape[2], rgb.shape[1], focal, center, axes)
                       for name, focal, center, axes in zip(
                           scene["camera_names"][:count], scene["focal_px"][:count],
                           scene["camera_center_m"][:count], scene["camera_axes_in_plate"][:count],
                           strict=True)]
            start = perf_counter()
            masks = ([detector(image) for image in rgb] if detector is not None else
                     [instance_masks(ids) for ids in scene["instance_ids"][:count]])
            detector_ms = (perf_counter()-start)*1000
            truth = Target.loads(str(scene["target_json"]))
            measured = scene["plate_from_brick"] if "plate_from_brick" in scene else None
        start = perf_counter()
        extra_mask_ms = 0.
        try:
            recover = (recover_three_views if third else recover_with_proposals if proposals
                       else recover_scored if scored else recover_instances)
            try:
                target, estimates = recover(cameras, masks)
            except ValueError:
                proposal_fit = recover_three_views if third else recover_with_proposals
                for extra_detector, merge in ((secondary, True), (fallback, False), (additional, False)):
                    if extra_detector is None:
                        continue
                    mask_start = perf_counter()
                    extra = [extra_detector(image) for image in rgb]
                    extra_mask_ms += (perf_counter()-mask_start)*1000
                    try:
                        target, estimates = proposal_fit(cameras, combine_views(masks, extra) if merge else extra)
                        break
                    except ValueError:
                        continue
                else:
                    raise
        except ValueError as exc:
            target, estimates = None, ()
            results[path.stem] = dict(status="rejected", reason=str(exc))
        if silhouette:
            try:
                geometric = recover_silhouette(cameras, rgb)
            except ValueError:
                pass
            else:
                if target is None:
                    target = geometric
                elif geometric != target:
                    target = None
                    results[path.stem] = dict(status="rejected",
                                              reason="Instance masks and colored silhouettes disagree")
        if target is not None:
            results[path.stem] = dict(status="correct" if target == truth else "incorrect",
                                      layout=json.loads(target.dumps()),
                                      method="bounds" if estimates else "silhouette",
                                      rms_px=[round(float(e.rms_pixels), 3) for e in estimates],
                                      position_sigma_mm=[e.position_sigma_mm for e in estimates],
                                      yaw_sigma_deg=[e.yaw_sigma_deg for e in estimates])
            if target == truth and estimates and measured is not None:
                positions = np.stack([e.position for e in estimates])
                errors_mm = np.linalg.norm(positions[:, None]-measured[None, :, :3, 3], axis=2)*1000
                rows, cols = linear_sum_assignment(errors_mm)
                yaw = np.rad2deg(np.arctan2(measured[cols, 1, 0], measured[cols, 0, 0]))
                errors_deg = abs((np.array([estimates[i].yaw for i in rows])-yaw+90) % 180-90)
                results[path.stem].update(position_error_mm=errors_mm[rows, cols].tolist(),
                                          yaw_error_deg=errors_deg.tolist())
        results[path.stem].update(mask_ms=round(detector_ms+extra_mask_ms, 3),
                                  geometry_ms=round((perf_counter()-start)*1000-extra_mask_ms, 3))
    return dict(counts=dict(Counter(row["status"] for row in results.values())),
                median_mask_ms=float(np.median([r["mask_ms"] for r in results.values()])),
                median_geometry_ms=float(np.median([r["geometry_ms"] for r in results.values()])),
                scenes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="One scene NPZ or the held-out directory")
    parser.add_argument("--weights", type=Path, help="Also evaluate the YOLO checkpoint")
    parser.add_argument("--output", type=Path, help="Write the complete JSON report")
    parser.add_argument("--target-out", type=Path, help="Export one accepted grid target")
    parser.add_argument("--corroborate", action="store_true", help="Allow cross-view support for weaker YOLO detections")
    parser.add_argument("--proposals", action="store_true", help="Use flipped inference and global proposal matching")
    parser.add_argument("--third-view", action="store_true", help="Try any pair of the three calibrated RGB views")
    parser.add_argument("--yolo-size", type=int, default=480)
    parser.add_argument("--secondary-weights", type=Path,
                        help="Try the complementary 480 px checkpoint after primary proposals reject")
    parser.add_argument("--stack-weights", type=Path, help="Try a separately trained 640 px stack checkpoint")
    parser.add_argument("--occlusion-weights", type=Path,
                        help="Try the additional occlusion checkpoint after the stack fallback")
    parser.add_argument("--silhouette", action="store_true",
                        help="Cross-check or recover layouts using grid silhouette matching")
    parser.add_argument("--confidence", type=float, default=.25)
    args = parser.parse_args()
    if args.yolo_size < 32 or args.yolo_size % 32:
        parser.error("Use a YOLO size divisible by 32")
    if not .001 <= args.confidence <= 1:
        parser.error("Use a detection confidence between 0.001 and 1")
    if args.corroborate and args.confidence != .25:
        parser.error("Corroboration uses its fixed strong and weak cutoffs")
    if args.proposals and (args.corroborate or args.confidence != .25 or not args.weights):
        parser.error("Proposal matching requires YOLO weights and its fixed confidence policy")
    if args.third_view and not args.proposals:
        parser.error("Three-view evaluation requires --proposals")
    if (args.secondary_weights or args.stack_weights) and not args.proposals:
        parser.error("Fallback checkpoints require --proposals")
    if args.occlusion_weights and not args.stack_weights:
        parser.error("--occlusion-weights requires --stack-weights")
    if args.silhouette and not args.weights:
        parser.error("--silhouette requires a learned checkpoint")
    paths = sorted(args.input.glob("*.npz")) if args.input.is_dir() else [args.input]
    if not paths:
        parser.error("No scenes found")
    report = {"reference_masks": evaluate(paths)}
    if args.weights:
        import torch
        from ultralytics import YOLO
        if not torch.version.hip or not torch.cuda.is_available():
            parser.error("Run learned-mask evaluation in the AMD ROCm environment")
        device = torch.device("cuda", torch.cuda.current_device())
        model = YOLO(str(args.weights))

        detector = yolo_detector(model, device, size=args.yolo_size, proposals=args.proposals,
                                 scored=args.corroborate, confidence=args.confidence)

        secondary = (yolo_detector(YOLO(str(args.secondary_weights)), device, size=480, proposals=True)
                     if args.secondary_weights else None)
        fallback = (yolo_detector(YOLO(str(args.stack_weights)), device, size=640, proposals=True)
                    if args.stack_weights else None)
        additional = (yolo_detector(YOLO(str(args.occlusion_weights)), device, size=640, proposals=True)
                      if args.occlusion_weights else None)
        report["yolo_masks"] = evaluate(paths, detector, scored=args.corroborate,
                                       proposals=args.proposals, third=args.third_view,
                                       secondary=secondary, fallback=fallback, additional=additional,
                                       silhouette=args.silhouette)
        report["yolo_masks"]["confidence"] = args.confidence
    if args.output:
        args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    if args.target_out:
        if len(paths) != 1:
            parser.error("Target export requires one scene file")
        mode = "yolo_masks" if args.weights else "reference_masks"
        selected = report[mode]["scenes"][paths[0].stem]
        if "layout" not in selected:
            parser.exit(1, f"Layout withheld: {selected['reason']}\n")
        with args.target_out.open("x", encoding="utf8") as handle:
            json.dump(selected["layout"], handle, indent=2)
    for mode, result in report.items():
        print(mode, result["counts"] if len(paths) > 1 else result["scenes"])


def yolo_detector(model, device, *, size=640, proposals=False, scored=False, confidence=.25):
    from perception.segmentation_metrics import Prediction
    from perception.train_segmentation import predict

    def detect(rgb):
        first = predict(model, "yolo", rgb, device, size)
        if proposals:
            flipped = predict(model, "yolo", rgb[:, ::-1].copy(), device, size)
            return ViewProposals(first, merge_detections(
                first, Prediction(flipped.masks[:, :, ::-1], flipped.scores)))
        return first if scored else first.masks[first.scores >= confidence]

    return detect


if __name__ == "__main__":
    main()
