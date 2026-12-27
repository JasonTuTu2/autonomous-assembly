"""OpenCV calibration and two-view geometry with a runnable synthetic chart."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

from perception.camera import Camera, HEIGHT, VERTICAL_FOV, WIDTH
from planning.structure import frame


def intrinsics(camera):
    cx, cy = (camera.width-1)/2, (camera.height-1)/2
    return np.array([[camera.focal, 0, cx], [0, camera.focal, cy], [0, 0, 1.]])


def pose_from_points(object_points, pixels, matrix, distortion=None):
    success, rvec, tvec = cv2.solvePnP(object_points, pixels, matrix, distortion,
                                       flags=cv2.SOLVEPNP_ITERATIVE)
    if not success:
        raise ValueError("Could not estimate pose from the supplied correspondences")
    rvec, tvec = cv2.solvePnPRefineLM(object_points, pixels, matrix, distortion, rvec, tvec)
    return cv2.Rodrigues(rvec)[0], tvec[:, 0]


def triangulate(cameras, pixels):
    """Triangulate corresponding undistorted points in plate coordinates."""
    if len(cameras) != len(pixels) or len({camera.name for camera in cameras}) < 2:
        raise ValueError("Triangulation needs corresponding points in distinct cameras")
    projections = [intrinsics(c) @ np.column_stack((c.axes.T, -c.axes.T @ c.center))
                   for c in cameras]
    pixels = np.asarray(pixels, dtype=float)
    if pixels.ndim != 3 or pixels.shape[2] != 2 or not np.isfinite(pixels).all():
        raise ValueError("Triangulation pixels must be finite XY arrays")
    constraints = np.concatenate([
        coordinates[:, :, None]*projection[2] - projection[:2]
        for coordinates, projection in zip(pixels, projections, strict=True)
    ], axis=1)
    _, singular, right = np.linalg.svd(constraints, full_matrices=False)
    homogeneous = right[:, -1]
    if (np.any(np.abs(homogeneous[:, 3]) < 1e-10)
            or np.any(singular[:, -2] < singular[:, 0]*1e-8)):
        raise ValueError("Triangulation is degenerate")
    points = homogeneous[:, :3] / homogeneous[:, 3, None]
    for camera in cameras:
        camera.project(points)  # Reject solutions behind either camera.
    return points


def fit_feature_pose(points, observations, *, max_rms_px=2.):
    """Fit a six-axis pose from indexed 2D features in calibrated views.

    Each observation is (camera, feature indices, pixels). Images can see
    different subsets of the object's features. All pixels are rectified.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Object features must be finite XYZ points")
    views = []
    feature_views = []
    for camera, indices, pixels in observations:
        indices = np.asarray(indices)
        pixels = np.asarray(pixels, dtype=float)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) < 4
                or len(np.unique(indices)) != len(indices)
                or np.any(indices < 0) or np.any(indices >= len(points))
                or pixels.shape != (len(indices), 2) or not np.isfinite(pixels).all()):
            raise ValueError("Each camera needs four or more distinct indexed features")
        principal = np.array([(camera.width-1)/2, (camera.height-1)/2])
        focal_drift = (pixels-principal)*camera.focal_sigma_px/camera.focal
        sigma = np.sqrt(.5**2 + camera.projection_sigma_px**2 + focal_drift**2)
        views.append((camera, points[indices], pixels, sigma))
        feature_views.append({int(index): pixel for index, pixel in zip(indices, pixels, strict=True)})
    if len({camera.name for camera, _, _, _ in views}) < 2:
        raise ValueError("Six-axis refinement requires two distinct cameras")

    def errors(params):
        rotation = Rotation.from_rotvec(params[3:])
        return [camera.project(rotation.apply(local)+params[:3])-pixels
                for camera, local, pixels, _ in views]

    def residual(params):
        return np.concatenate([(error/view[3]).ravel() for error, view in
                               zip(errors(params), views, strict=True)])

    seeds = []
    common = sorted(set.intersection(*(set(view) for view in feature_views)))
    if len(common) >= 3:
        try:
            reconstructed = triangulate([view[0] for view in views],
                                         [[features[index] for index in common] for features in feature_views])
            local = points[common]
            if np.linalg.matrix_rank(local-local.mean(axis=0)) >= 2:
                rotation, _ = Rotation.align_vectors(reconstructed-reconstructed.mean(axis=0),
                                                     local-local.mean(axis=0))
                seeds.append(np.r_[reconstructed.mean(axis=0)-rotation.apply(local.mean(axis=0)),
                                   rotation.as_rotvec()])
        except ValueError:
            pass
    for camera, local, pixels, _ in views:
        try:
            rotation, position = pose_from_points(local, pixels, intrinsics(camera))
            seeds.append(np.r_[camera.center+camera.axes @ position,
                               Rotation.from_matrix(camera.axes @ rotation).as_rotvec()])
        except (ValueError, cv2.error):
            continue
    fits = []
    for seed in seeds:
        try:
            fit = least_squares(residual, seed, x_scale=[.01, .01, .01, .2, .2, .2],
                                loss="soft_l1", max_nfev=60)
        except (ValueError, cv2.error):
            continue
        pixel_errors = errors(fit.x)
        rms = np.sqrt(np.mean(np.concatenate(pixel_errors)**2))
        if (fit.success and all(np.sqrt(np.mean(error**2)) <= max_rms_px for error in pixel_errors)
                and np.linalg.matrix_rank(fit.jac) == 6):
            fits.append((rms, fit))
    if not fits:
        raise ValueError("Feature views did not support a common six-axis pose")
    rms, best = min(fits, key=lambda item: item[0])
    for other_rms, other in fits:
        rotation_delta = Rotation.from_rotvec(other.x[3:]).inv()*Rotation.from_rotvec(best.x[3:])
        if other_rms-rms < .2 and (np.linalg.norm(other.x[:3]-best.x[:3]) > .001
                                  or rotation_delta.magnitude() > np.deg2rad(3)):
            raise ValueError("Feature views support more than one six-axis pose")
    covariance = np.linalg.pinv(best.jac.T @ best.jac)*max(1., np.mean(residual(best.x)**2))
    return best.x[:3], Rotation.from_rotvec(best.x[3:]).as_matrix(), rms, covariance


def fit_brick_corners(views, seed):
    """Associate observed silhouette corners near a plate-frame XYZ/yaw/tilt seed."""
    from perception.layout import BODY_POINTS

    rotation = Rotation.from_euler("ZYX", seed[3:], degrees=True)
    expected = rotation.apply(BODY_POINTS)+seed[:3]
    observations = []
    for camera, mask in views:
        if np.count_nonzero(mask) < 40:
            continue
        predicted = camera.project(expected)
        indices = ConvexHull(predicted).vertices
        image = mask.astype(np.uint8)*255
        corners = cv2.goodFeaturesToTrack(image, 60, .05, 4, blockSize=5)
        if corners is None:
            continue
        corners = cv2.cornerSubPix(image, corners, (2, 2), (-1, -1),
                                   (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, .03))
        pixels = corners.reshape(-1, 2)
        distances = np.linalg.norm(predicted[indices, None]-pixels, axis=2)
        nearest = np.argmin(distances, axis=1)
        matched = (distances[np.arange(len(indices)), nearest] <= 4.)
        # An occlusion corner close to two projected corners is not a correspondence.
        matched &= np.bincount(nearest, minlength=len(pixels))[nearest] == 1
        if np.count_nonzero(matched) >= 4:
            observations.append((camera, indices[matched], pixels[nearest[matched]]))
    if len(observations) < 2:
        raise ValueError("Too few views show four identifiable brick corners")
    position, axes, rms, covariance = fit_feature_pose(BODY_POINTS, observations, max_rms_px=1.5)
    angle = (rotation.inv()*Rotation.from_matrix(axes)).magnitude()
    if np.linalg.norm(position-seed[:3]) > .002 or angle > np.deg2rad(6):
        raise ValueError("Corner pose is inconsistent with the nearby RGB estimate")
    return position, axes, rms, covariance


def calibrate_images(paths, pattern, square_m):
    """Fit lens intrinsics from multiple views of a measured checkerboard."""
    if min(pattern) < 3 or not np.isfinite(square_m) or square_m <= 0:
        raise ValueError("Use at least 3 by 3 inner corners and a positive square size")
    cols, rows = pattern
    points = np.zeros((cols*rows, 3), dtype=np.float32)
    points[:, :2] = np.array([(x, y) for y in range(rows) for x in range(cols)]) * square_m
    image_size = None
    corners = []
    used = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read calibration image {path}")
        size = image.shape[::-1]
        if image_size is not None and image_size != size:
            raise ValueError("Calibration images must use the same resolution")
        image_size = size
        found, pixels = cv2.findChessboardCornersSB(image, pattern)
        if found:
            corners.append(pixels)
            used.append(str(path))
    if len(corners) < 8:
        raise ValueError("At least eight detected checkerboard images are required")
    rms, matrix, distortion, _, _, intrinsics_std, _, per_view = cv2.calibrateCameraExtended(
        [points]*len(corners), corners, image_size, None, None)
    return {
        "width": image_size[0], "height": image_size[1], "matrix": matrix.tolist(),
        "distortion": distortion.ravel().tolist(), "rms_px": float(rms),
        "intrinsics_std": intrinsics_std.ravel().tolist(),
        "per_view_rms_px": per_view.ravel().tolist(), "images": used,
    }


def mount_from_checkerboard(path, calibration, pattern, square_m, mount_from_board, *, reverse=False):
    """Locate the camera relative to the plate or tool holding a measured target."""
    if min(pattern) < 3 or not np.isfinite(square_m) or square_m <= 0:
        raise ValueError("Expected a positive square size and at least 3 by 3 inner corners")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (calibration["height"], calibration["width"]):
        raise ValueError("Mount image must match the intrinsics resolution")
    found, pixels = cv2.findChessboardCornersSB(image, pattern)
    if not found:
        raise ValueError("Checkerboard is missing from the mount image")
    pixels = pixels.reshape(-1, 2).astype(float)
    if reverse:
        pixels = pixels[::-1].copy()
    points = np.zeros((len(pixels), 3))
    points[:, :2] = np.array([(x, y) for y in range(pattern[1]) for x in range(pattern[0])])*square_m
    matrix = np.asarray(calibration["matrix"], dtype=float)
    distortion = np.asarray(calibration["distortion"], dtype=float)
    rotation, position = pose_from_points(points, pixels, matrix, distortion)
    if np.min((points @ rotation.T + position)[:, 2]) <= 0:
        raise ValueError("Checkerboard pose is behind the camera")
    projected, _ = cv2.projectPoints(points, cv2.Rodrigues(rotation)[0], position, matrix, distortion)
    rms = float(np.sqrt(np.mean(np.sum((projected[:, 0]-pixels)**2, axis=1))))
    if rms > 1.:
        raise ValueError(f"Checkerboard reprojection error is {rms:.2f} px RMS")
    mount = np.asarray(mount_from_board, dtype=float)
    if mount.shape != (4, 4) or not np.allclose(mount[3], [0, 0, 0, 1]):
        raise ValueError("Expected a 4x4 plate-from-board or tool-from-board transform")
    mount = frame(mount[:3, 3], mount[:3, :3])
    return mount @ frame(-rotation.T @ position, rotation.T), rms


def rectifier(calibration, name, center, axes):
    """Create an RGB rectifier and the matching pinhole camera for a measured mount."""
    width, height = calibration["width"], calibration["height"]
    matrix = np.array(calibration["matrix"], dtype=float)
    distortion = np.array(calibration["distortion"], dtype=float)
    focal = float(np.mean(matrix.diagonal()[:2]))
    focal_std = np.asarray(calibration.get("intrinsics_std", (0., 0.)))[:2]
    camera = Camera(name, width, height, focal, np.asarray(center), np.asarray(axes),
                    projection_sigma_px=float(calibration.get("rms_px", 0.)),
                    focal_sigma_px=float(np.linalg.norm(focal_std)/2))
    maps = cv2.initUndistortRectifyMap(matrix, distortion, None, intrinsics(camera),
                                      (width, height), cv2.CV_32FC1)

    def rectify(rgb):
        if rgb.shape != (height, width, 3):
            raise ValueError("RGB input resolution differs from camera calibration")
        return cv2.remap(rgb, *maps, cv2.INTER_LINEAR)

    return camera, rectify


def chart_demo():
    pattern = (8, 6)
    pitch, side = .008, 64
    cols, rows = (pattern[0]+1, pattern[1]+1)
    chart = np.indices((rows, cols)).sum(axis=0) % 2
    chart = np.repeat(np.repeat(chart*255, side, axis=0), side, axis=1).astype(np.uint8)
    object_points = np.array([(x*pitch, y*pitch, 0) for y in range(1, rows)
                              for x in range(1, cols)], dtype=np.float32)
    corners = np.array([[0, 0, 0], [cols*pitch, 0, 0], [cols*pitch, rows*pitch, 0],
                        [0, rows*pitch, 0]], dtype=np.float32)
    source = np.array([[-.5, -.5], [chart.shape[1]-.5, -.5],
                       [chart.shape[1]-.5, chart.shape[0]-.5], [-.5, chart.shape[0]-.5]],
                      dtype=np.float32)
    focal = HEIGHT/(2*np.tan(np.deg2rad(VERTICAL_FOV/2)))
    matrix = intrinsics(Camera("virtual", WIDTH, HEIGHT, focal, np.zeros(3), np.eye(3)))
    rng = np.random.default_rng(42)
    detections = []
    for _ in range(16):
        rotation = rng.uniform([-.40, -.40, -.22], [.40, .40, .22])
        position = rng.uniform([-.055, -.045, .135], [-.016, -.012, .27])
        projected, _ = cv2.projectPoints(corners, rotation, position, matrix, None)
        transform = cv2.getPerspectiveTransform(source, projected.reshape(-1, 2))
        image = cv2.warpPerspective(chart, transform, (WIDTH, HEIGHT), borderValue=145)
        success, features = cv2.findChessboardCornersSB(image, pattern)
        if success:
            detections.append(features)
    if len(detections) < 8:
        raise RuntimeError("Too few calibration chart detections")
    rms, fitted, distortion, _, _ = cv2.calibrateCamera(
        [object_points]*len(detections), detections, (WIDTH, HEIGHT), None, None)

    # Use known correspondences to verify extrinsics and triangulation independently.
    cameras = (Camera("a", WIDTH, HEIGHT, focal, np.array([0, 0, -.15]), np.eye(3)),
               Camera("b", WIDTH, HEIGHT, focal, np.array([.06, .01, -.15]), np.eye(3)))
    points = object_points.astype(float) + [0, 0, .015]
    pixels = [camera.project(points) for camera in cameras]
    r, t = pose_from_points(points, pixels[0], matrix)
    error = np.max(np.linalg.norm(triangulate(cameras, pixels)-points, axis=1))
    if rms > .5 or abs(fitted[0, 0]-focal) > 5 or error > 1e-5 or not (
            np.allclose(r, np.eye(3), atol=1e-5) and np.allclose(t, [0, 0, .15], atol=1e-5)):
        raise RuntimeError("Calibration geometry smoke check failed")
    print(f"{len(detections)} charts, reprojection {rms:.3f} px RMS, "
          f"focal {fitted[0, 0]:.2f} px vs {focal:.2f} px")
    print(f"PnP and triangulation passed, maximum triangulation error {error*1000:.6f} mm")

    tilt = Rotation.from_euler("xyz", [12, -8, 23], degrees=True)
    origin = np.array([.002, -.005, .021])
    indices = (np.arange(0, 30), np.arange(16, len(points)))
    observations = [(camera, index, camera.project(tilt.apply(object_points[index])+origin))
                    for camera, index in zip(cameras, indices, strict=True)]
    position, orientation, fit_rms, covariance = fit_feature_pose(object_points, observations)
    if not (np.allclose(position, origin, atol=1e-6)
            and np.allclose(orientation, tilt.as_matrix(), atol=1e-5)
            and np.all(np.linalg.eigvalsh(covariance) > 0)):
        raise RuntimeError("Multi-view six-axis refinement smoke check failed")
    print(f"Six-axis refinement passed at {fit_rms:.6f} px RMS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", help="Measured checkerboard images")
    parser.add_argument("--pattern", type=int, nargs=2, default=(8, 6), metavar=("COLS", "ROWS"))
    parser.add_argument("--square-mm", type=float, help="Measured checkerboard square width")
    parser.add_argument("--output", type=Path, help="Write measured intrinsics and lens distortion")
    parser.add_argument("--mount-image", type=Path, help="Calibrate a mounted camera from an image of a known board")
    parser.add_argument("--intrinsics", type=Path, help="Lens calibration JSON for the mounted camera")
    parser.add_argument("--mount-from-board", type=Path, help="Measured plate-from-board or tool-from-board matrix")
    parser.add_argument("--reverse-corners", action="store_true", help="Use the opposite marked checkerboard origin")
    args = parser.parse_args()
    if args.mount_image:
        if args.images or any(value is None for value in (args.intrinsics, args.mount_from_board,
                                                          args.square_mm, args.output)):
            parser.error("--mount-image requires --intrinsics, --mount-from-board, --square-mm and --output")
        try:
            calibration = json.loads(args.intrinsics.read_text(encoding="utf8"))
            mount = json.loads(args.mount_from_board.read_text(encoding="utf8"))
            pose, rms = mount_from_checkerboard(args.mount_image, calibration, tuple(args.pattern),
                                               args.square_mm/1000, mount, reverse=args.reverse_corners)
            with args.output.open("x", encoding="utf8") as output:
                json.dump(pose.tolist(), output, indent=2)
        except (KeyError, ValueError, OSError, cv2.error) as exc:
            parser.error(str(exc))
        print(f"Camera mount calibrated at {rms:.3f} px RMS")
        return
    if args.intrinsics or args.mount_from_board or args.reverse_corners:
        parser.error("Mount calibration options require --mount-image")
    if args.images is None:
        if args.output or args.square_mm is not None:
            parser.error("--square-mm and --output require --images")
        chart_demo()
        return
    if args.square_mm is None or args.output is None:
        parser.error("--images requires --square-mm and --output")
    try:
        result = calibrate_images(args.images, tuple(args.pattern), args.square_mm/1000)
        with args.output.open("x", encoding="utf8") as output:
            json.dump(result, output, indent=2)
    except (ValueError, OSError, cv2.error) as exc:
        parser.error(str(exc))
    print(f"{len(result['images'])} checkerboard views at {result['rms_px']:.3f} px RMS")


if __name__ == "__main__":
    main()
