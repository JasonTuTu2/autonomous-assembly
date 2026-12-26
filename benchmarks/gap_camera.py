"""Sweep two wrist-camera placements to first contact and compare visibility."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from simulation.cameras import _render, HEIGHT, WIDTH
from simulation.gap_camera_concept import GAP_CAMERA, HIGHER_LENS, LENS, concept_scene, place_preview


def sweep(yaw, lens):
    sim = concept_scene(lens=lens, yaw=yaw)
    model, data = sim.model, sim.data
    lower, held, plate = (model.body(name).id for name in ("part0", "part1", "plate"))
    names = [model.geom(i).name for i in range(model.ngeom)]
    studs = [i for i, name in enumerate(names) if name.startswith("part0_view_stud")]
    tubes = [i for i, name in enumerate(names) if name.startswith("part1_view_tube")]
    bracket = [i for i, name in enumerate(names) if name.startswith("gap_mount_")]
    obstacles = np.flatnonzero(
        (np.isin(model.geom_bodyid, (lower, held)) & (model.geom_group == 3))
        | (model.geom_bodyid == plate))
    samples, images = [], []
    with mujoco.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        for tenths_mm in range(40, -11, -1):
            gap = tenths_mm/10000
            place_preview(sim, gap, yaw)
            first_contact = any(
                set(model.geom_bodyid[pair.geom]) == {lower, held} and pair.dist <= 0
                for pair in data.contact)
            clearance = min(mujoco.mj_geomDistance(model, data, a, int(b), .2, None)
                            for a in bracket for b in obstacles)
            frames, labels = _render(sim, renderer, labels=True, names=(GAP_CAMERA,), timestamp=0.)
            ids, types = np.moveaxis(labels[0][1], -1, 0)
            ids = ids[types == mujoco.mjtObj.mjOBJ_GEOM]
            counts = np.bincount(ids, minlength=model.ngeom)
            samples.append(dict(gap_mm=tenths_mm/10, stud_pixels=int(counts[studs].sum()),
                                studs_visible=int(np.count_nonzero(counts[studs] >= 4)),
                                underside_pixels=int(counts[tubes].sum()),
                                mount_clearance_mm=clearance*1000, contact=first_contact))
            images.append(frames[0].rgb.copy())
            if first_contact:
                return samples, (images[0], images[-2])
    raise RuntimeError(f"No brick-to-brick contact in the {yaw}° sweep")


def montage(results, path):
    """Place the two real camera frames for each sweep side by side."""
    pad = 16
    width, height = 450, 338
    row_height = height+66
    canvas = np.full((4*row_height+pad, 2*width+3*pad, 3), (20, 24, 31), np.uint8)
    for row, (yaw, name, samples, frames) in enumerate(results):
        label_y = row*row_height+pad+14
        cv2.putText(canvas, f"{yaw} deg | {name}", (pad, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (240, 240, 240), 1, cv2.LINE_AA)
        for col, (rgb, sample) in enumerate(zip(frames, (samples[0], samples[-2]), strict=True)):
            x, y = pad+col*(width+pad), label_y+9
            canvas[y:y+height, x:x+width] = cv2.resize(rgb[:, :, ::-1], (width, height),
                                                      interpolation=cv2.INTER_AREA)
            title = (f"{sample['gap_mm']:.1f} mm above seat | "
                     f"{sample['studs_visible']} studs | {sample['underside_pixels']} tube px")
            cv2.putText(canvas, title, (x, y+height+19), cv2.FONT_HERSHEY_SIMPLEX,
                        .53, (200, 211, 225), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, report = [], {}
    for yaw in (0, 90):
        for name, lens in (("Current low angle", LENS), ("Higher angle", HIGHER_LENS)):
            samples, images = sweep(yaw, lens)
            rows.append((yaw, name, samples, images))
            report[f"{yaw} {name}"] = samples
            print(yaw, name, "last before contact", samples[-2], "first contact", samples[-1],
                  "min mount clearance", min(s["mount_clearance_mm"] for s in samples))
    montage(rows, args.output/"comparison.png")
    (args.output/"sweep.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
