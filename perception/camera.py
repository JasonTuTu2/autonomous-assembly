"""Pinhole calibration shared by the simulator and RGB estimator."""
from dataclasses import dataclass

import numpy as np

WIDTH, HEIGHT = 640, 480
FIXED_CAMERA_ROLES = ("overhead", "oblique", "opposite")
WRIST_CAMERA_ROLE = "gripper-gap-camera"
DIAGONAL_FOV = 75
VERTICAL_FOV = np.rad2deg(2 * np.arctan(
    HEIGHT / np.hypot(WIDTH, HEIGHT) * np.tan(np.deg2rad(DIAGONAL_FOV / 2))))


@dataclass(frozen=True)
class Camera:
    name: str
    width: int
    height: int
    focal: float
    center: np.ndarray
    axes: np.ndarray
    projection_sigma_px: float = 0.
    focal_sigma_px: float = 0.

    def project(self, points):
        """Map plate-frame metres to pixel centres (X right, Y down)."""
        local = (points - self.center) @ self.axes
        if np.any(local[..., 2] <= 0):
            raise ValueError("Projected point is behind the camera")
        principal = (np.array([self.width, self.height]) - 1) / 2
        return self.focal * local[..., :2] / local[..., 2, None] + principal


@dataclass(frozen=True)
class Frame:
    camera: Camera
    rgb: np.ndarray
    captured_s: float | None = None


def validate_pair(frames, *, now_s=None, max_age_s=.15, max_skew_s=.025):
    if not frames:
        raise ValueError("No camera frames received")
    if now_s is not None and not np.isfinite(now_s):
        raise ValueError("Invalid camera stream clock")
    stamps = [frame.captured_s for frame in frames]
    if all(stamp is None for stamp in stamps) and now_s is None:
        return  # Saved images need no live freshness check.
    if any(stamp is None or not np.isfinite(stamp) for stamp in stamps):
        raise ValueError("Missing camera capture timestamp")
    if max(stamps)-min(stamps) > max_skew_s:
        raise ValueError("Camera captures are out of sync")
    if now_s is not None and (min(stamps) < now_s-max_age_s or max(stamps) > now_s):
        raise ValueError("Camera capture is stale or from the future")
