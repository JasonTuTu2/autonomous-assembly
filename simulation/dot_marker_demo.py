"""Compare four passive surface dots with unmarked contour feedback."""
import argparse
from functools import partial
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

from robotics.assembly import MAX_PRESS
from robotics.recovery import Fault, Issue
from simulation.apriltag_demo import ORIGIN, compare
from simulation.brick import LENGTH, WIDTH, numbers

DOTS = np.array([[-.0105, WIDTH/2+.00002, .0030], [.0105, WIDTH/2+.00002, .0065],
                 [-LENGTH/2-.00002, -.0046, .0064], [-LENGTH/2-.00002, .0046, .0030]])
NORMALS = np.array([[0., 1., 0.], [0., 1., 0.], [-1., 0., 0.], [-1., 0., 0.]])
END_FACE_DOTS = np.array([
    [-LENGTH/2-.00002, -.005, .008], [-LENGTH/2-.00002, .005, .002],
    [LENGTH/2+.00002, -.005, .002], [LENGTH/2+.00002, .005, .008],
])
END_FACE_NORMALS = np.array([[-1., 0., 0.], [-1., 0., 0.],
                             [1., 0., 0.], [1., 0., 0.]])


def decorate(brick, name, *, dots=DOTS, normals=NORMALS):
    for index, (point, normal) in enumerate(zip(dots, normals, strict=True)):
        ET.SubElement(brick, "geom", name=f"{name}_tag_dot{index}", type="cylinder",
                      pos=numbers(point), zaxis=numbers(normal), size=".0012 .000006",
                      rgba="1 1 1 1", group="2", contype="0", conaffinity="0", mass="0")


def observations_for(frame, position, rotation, dots, normals, intensity_centers=False):
    expected = frame.camera.project(rotation.apply(dots)+position)
    faces = rotation.apply(normals)
    visible = np.flatnonzero(np.einsum(
        "ij,ij->i", faces, frame.camera.center-position-rotation.apply(dots)) > 0)
    if not len(visible):
        return ()
    rgb = frame.rgb
    brightness = rgb.min(axis=2)
    mask = ((brightness > 140) & (np.ptp(rgb, axis=2) < 24)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    width_scale = frame.camera.width/640
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = (area >= 3*width_scale**2) & (area <= 120*width_scale**2)
    centers = centers[1:][keep]
    if not len(centers):
        return ()
    distance = np.linalg.norm(expected[visible, None]-centers[None], axis=2)
    rows, cols = linear_sum_assignment(distance)
    if intensity_centers:
        for col in cols:
            x, y, width, height = stats[1:][keep][col, :4]
            left, top = max(0, x-1), max(0, y-1)
            patch = brightness[top:y+height+1, left:x+width+1].astype(float)
            border = np.r_[patch[0], patch[-1], patch[:, 0], patch[:, -1]]
            weights = np.maximum(patch-np.median(border), 0)
            iy, ix = np.indices(patch.shape)
            if weights.sum():
                centers[col] = [left + (ix*weights).sum()/weights.sum(),
                                top + (iy*weights).sum()/weights.sum()]
    return [(int(visible[row]), centers[col]) for row, col in zip(rows, cols, strict=True)
            if distance[row, col] < 24*width_scale]


def estimate(frames, guess, yaw, *, dots=DOTS, normals=NORMALS, intensity_centers=False):
    rotation = Rotation.from_euler("z", yaw, degrees=True)
    position = guess-ORIGIN
    observations = [(frame.camera, *observation) for frame in frames
                    for observation in observations_for(frame, position, rotation, dots, normals,
                                                        intensity_centers)]
    names = sorted({camera.name for camera, _, _ in observations})
    count = len({index for _, index, _ in observations})
    if len(names) < 2 or count < 3:
        raise Fault(Issue.VISION, f"Only {count} dots seen across {len(names)} cameras")

    def residual(params):
        points = Rotation.from_rotvec(params[3:]).apply(dots)+params[:3]
        return np.concatenate([camera.project(points[index])-pixels
                               for camera, index, pixels in observations])

    seed = np.r_[position, rotation.as_rotvec()]
    limit = np.array([.005, .005, .005, .22, .22, .22])
    fit = least_squares(residual, seed, bounds=(seed-limit, seed+limit),
                        x_scale=[.001, .001, .001, .1, .1, .1], loss="soft_l1")
    rms = float(np.sqrt(np.mean(fit.fun**2)))
    if not fit.success or rms > 1.5 or np.any(np.abs(fit.x-seed) > .99*limit):
        raise Fault(Issue.VISION, f"Dot pose fit was inconsistent ({rms:.2f} px RMS)")
    return fit.x[:3]+ORIGIN, Rotation.from_rotvec(fit.x[3:]).as_matrix(), rms, names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaw", type=int, choices=(0, 90), default=90)
    parser.add_argument("--high-resolution", action="store_true")
    parser.add_argument("--intensity-centers", action="store_true")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--opposite-end", action="store_true")
    layout.add_argument("--end-face-layout", action="store_true",
                        help="Use the same two diagonal dots on each short end for either yaw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    resolution = (1280, 960) if args.high_resolution else None
    dots, normals = ((END_FACE_DOTS, END_FACE_NORMALS) if args.end_face_layout
                     else (DOTS.copy(), NORMALS.copy()))
    if args.opposite_end:
        dots[2:, 0] *= -1
        normals[2:, 0] *= -1
    weighted = args.intensity_centers or args.end_face_layout
    trials = compare(args.yaw, resolution, decoration=partial(decorate, dots=dots, normals=normals),
                     estimator=partial(estimate, dots=dots, normals=normals,
                                       intensity_centers=weighted))
    report = dict(yaw=args.yaw, held_resolution=resolution or (640, 480),
                  abort_threshold_n=MAX_PRESS, dots_m=dots.tolist(), intensity_centers=weighted,
                  trials=trials)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    for name, row in trials.items():
        print(name, "verified" if row["verified"] else row["fault"], row["peak_press_n"], "N peak")


if __name__ == "__main__":
    main()
