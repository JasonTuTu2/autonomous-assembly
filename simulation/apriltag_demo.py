"""Compare a rendered AprilTag and contour feedback on the same one-brick build."""
import argparse
from functools import partial
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from perception.calibration import intrinsics
from planning.structure import Brick, Target
from robotics.assembly import DEST, MAX_PRESS
from robotics.recovery import Fault, Issue
from simulation.brick import HEIGHT, WIDTH, numbers
from simulation.vision_assembly import build_replica

TAG_ID = 7
SIZE = .0068  # Black square, excluding the white margin.
TAG_CENTER = np.array([.009, WIDTH/2 + .00002, HEIGHT/2])
TAG_AXES = np.array([[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]])
CORNERS = SIZE/2 * np.array([[-1., -1., 0.], [1., -1., 0.],
                             [1., 1., 0.], [-1., 1., 0.]])
ORIGIN = np.r_[DEST, HEIGHT]


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)


def decorate(brick, name, *, tag_center=TAG_CENTER):
    """Render the printed cells as massless, non-colliding surface geometry."""
    grid = cv2.aruco.generateImageMarker(dictionary(), TAG_ID, 6)
    cell = SIZE / len(grid)

    def square(label, center, half, color):
        ET.SubElement(brick, "geom", name=f"{name}_tag_{label}", type="box",
                      pos=numbers(center), size=numbers([half, .000004, half]),
                      rgba=numbers([color, color, color, 1]), group="2",
                      contype="0", conaffinity="0", mass="0")

    square("paper", tag_center-[0, .000008, 0], SIZE/2+cell, .95)
    for row, col in np.argwhere(grid == 0):
        offset = np.array([(col+.5)*cell-SIZE/2, (row+.5)*cell-SIZE/2, 0.])
        square(f"{row}_{col}", tag_center + TAG_AXES @ offset, cell/2, .015)


def estimate(frames, detector, guess, yaw, *, tag_center=TAG_CENTER):
    """Fit actual detected corners, using the commanded pose to resolve planar ambiguity."""
    observations = []
    for frame in frames:
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY))
        if ids is not None:
            for marker, pixels in zip(ids.ravel(), corners, strict=True):
                if marker == TAG_ID:
                    observations.append((frame.camera, pixels.reshape(4, 2).astype(float)))
    if not observations:
        raise Fault(Issue.VISION, "AprilTag was not detected in the held-brick cameras")

    points = CORNERS @ TAG_AXES.T + tag_center
    seeds = []
    for camera, pixels in observations:
        _, rotations, translations, _ = cv2.solvePnPGeneric(
            CORNERS, pixels, intrinsics(camera), None, flags=cv2.SOLVEPNP_IPPE)
        for rvec, translation in zip(rotations, translations, strict=True):
            tag_rotation = camera.axes @ cv2.Rodrigues(rvec)[0]
            rotation = tag_rotation @ TAG_AXES.T
            position = camera.center + camera.axes @ translation.ravel() - rotation @ tag_center
            if np.isfinite(position).all() and np.isfinite(rotation).all():
                seeds.append(np.r_[position, Rotation.from_matrix(rotation).as_rotvec()])

    def residual(params):
        corners = Rotation.from_rotvec(params[3:]).apply(points) + params[:3]
        return np.concatenate([(camera.project(corners)-pixels).ravel()
                               for camera, pixels in observations])

    fits = []
    for seed in seeds:
        try:
            fit = least_squares(residual, seed, x_scale=[.01, .01, .01, .2, .2, .2])
        except ValueError:
            continue
        rms = np.sqrt(np.mean(fit.fun**2))
        rotation = Rotation.from_rotvec(fit.x[3:]).as_matrix()
        distance = np.linalg.norm(fit.x[:3]+ORIGIN-guess)
        angle = np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
        yaw_error = abs((angle-yaw+90) % 180-90)
        if fit.success and rms <= 1 and distance <= .006 and yaw_error <= 15 and rotation[2, 2] > .95:
            fits.append((rms + distance*100, fit.x[:3]+ORIGIN, rotation, rms))
    if not fits:
        raise Fault(Issue.VISION, "AprilTag corners did not support a pose near the planned placement")
    _, position, rotation, rms = min(fits, key=lambda item: item[0])
    return position, rotation, rms, [camera.name for camera, _ in observations]


def compare(yaw, resolution=None, *, tag_center=TAG_CENTER, decoration=None, estimator=None):
    target = Target((Brick(0, 0, 0, yaw),))
    rows = [(0, 0, 0, yaw, "width")]
    if estimator is None:
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(dictionary(), parameters)
        estimator = partial(estimate, detector=detector, tag_center=tag_center)
    if decoration is None:
        decoration = partial(decorate, tag_center=tag_center)
    return compare_target(target, rows, resolution, decoration=decoration, estimator=estimator)


def compare_target(target, rows, resolution=None, *, decoration, estimator, fallback=False,
                   compliant=False, trace_seating=False, force_guided=False, modes=(False, True)):
    """Use the same planned sequence and force checks in both workcells."""
    report = {}
    for marked in modes:
        samples = []
        trial = None

        def observe(assembly, index, guess, angle, *, contour, capture_views, names):
            nonlocal trial
            trial = assembly
            marker = False
            # Simulator truth is used only after estimation, to score the result.
            if marked:
                try:
                    position, rotation, rms, views = estimator(
                        capture_views(assembly.sim, names=names), guess=guess, yaw=angle)
                    if fallback and np.linalg.norm(position[:2]-guess[:2]) > .002:
                        raise Fault(Issue.VISION, "Dot estimate outside the alignment envelope")
                    marker = True
                except Fault as fault:
                    if not fallback or fault.issue != Issue.VISION:
                        raise
                    print(f"{assembly.sim.data.time:.3f}s using contours: {fault}", flush=True)
                    position = contour(assembly, index, guess, angle)
            else:
                position = contour(assembly, index, guess, angle)
            body = assembly.sim.data.body(assembly.names[index])
            sample = dict(time_s=float(assembly.sim.data.time), phase=assembly.phase, brick=index+1,
                          position_error_mm=float(np.linalg.norm(position-body.xpos)*1000),
                          source="markers" if marker else "contours")
            if marker:
                delta = rotation.T @ body.xmat.reshape(3, 3)
                sample.update(rotation_error_deg=float(np.rad2deg(Rotation.from_matrix(delta).magnitude())),
                              reprojection_rms_px=float(rms), marker_views=views)
            samples.append(sample)
            return position

        fault = None
        try:
            trial = build_replica(target, rows, None, True, True, False, True, "low-third", True,
                                  brick_decoration=decoration if marked else None,
                                  held_estimator=observe,
                                  held_resolution=resolution, compliant=compliant,
                                  trace_seating=trace_seating, force_guided=force_guided)
        except Fault as exc:
            fault = str(exc)
        report["marked" if marked else "unmarked"] = dict(
            verified=fault is None, fault=fault, samples=samples,
            completed=None if trial is None else trial.completed,
            phase=None if trial is None else trial.phase,
            peak_press_n=None if trial is None else trial.peak_press,
            final_error_mm=None if fault else trial.error_mm,
            final_angle_deg=None if fault else trial.angle_deg,
            seating_trace=[] if trial is None else trial.seating_trace)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--yaw", type=int, choices=(0, 90), default=90)
    parser.add_argument("--high-resolution", action="store_true", help="Use 1280×960 held-pose frames")
    parser.add_argument("--opposite-end", action="store_true", help="Move the tag toward the opposite end")
    args = parser.parse_args()
    resolution = (1280, 960) if args.high_resolution else None
    tag_center = TAG_CENTER.copy()
    if args.opposite_end:
        tag_center[0] *= -1
    report = dict(yaw=args.yaw, held_resolution=resolution or (640, 480), tag_center_m=tag_center.tolist(),
                  abort_threshold_n=MAX_PRESS, trials=compare(args.yaw, resolution, tag_center=tag_center))
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    for name, row in report["trials"].items():
        print(name, "verified" if row["verified"] else row["fault"], row["peak_press_n"], "N peak")


if __name__ == "__main__":
    main()
