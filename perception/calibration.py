"""OpenCV calibration and two-view geometry with a runnable synthetic chart."""
import cv2
import numpy as np

from perception.camera import Camera, HEIGHT, VERTICAL_FOV, WIDTH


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
    projections = [intrinsics(c) @ np.column_stack((c.axes.T, -c.axes.T @ c.center))
                   for c in cameras]
    homogeneous = cv2.triangulatePoints(*projections, *[np.asarray(p).T for p in pixels])
    if np.any(np.abs(homogeneous[3]) < 1e-10):
        raise ValueError("Triangulation is degenerate")
    points = (homogeneous[:3] / homogeneous[3]).T
    for camera in cameras:
        camera.project(points)  # Reject solutions behind either camera.
    return points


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


if __name__ == "__main__":
    chart_demo()
