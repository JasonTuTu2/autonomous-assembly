"""Portable RGB scan captures and deterministic assembly checkpoint traces."""
from pathlib import Path

import numpy as np

from perception.camera import Camera, Frame, validate_pair


def save_capture(path, frames, *, max_skew_s=.025):
    frames = tuple(frames)
    validate_pair(frames, max_skew_s=max_skew_s)
    if len({view.rgb.shape for view in frames}) != 1:
        raise ValueError("Scan export needs all selected cameras at the same calibrated resolution")
    np.savez_compressed(
        path,
        rgb=np.stack([f.rgb for f in frames]),
        camera_names=[f.camera.name for f in frames],
        focal_px=[f.camera.focal for f in frames],
        camera_center_m=np.stack([f.camera.center for f in frames]),
        camera_axes_in_plate=np.stack([f.camera.axes for f in frames]),
        captured_s=np.array([f.captured_s for f in frames], dtype=float),
        projection_sigma_px=[f.camera.projection_sigma_px for f in frames],
        focal_sigma_px=[f.camera.focal_sigma_px for f in frames],
    )


def load_capture(path):
    with np.load(path, allow_pickle=False) as data:
        rgb = data["rgb"]
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Capture does not contain uint8 RGB images")
        zeros = np.zeros(len(rgb))
        frames = tuple(
            Frame(Camera(str(name), rgb.shape[2], rgb.shape[1], float(focal), center, axes, sigma, focal_sigma),
                  image, None if np.isnan(stamp) else float(stamp))
            for name, focal, center, axes, sigma, focal_sigma, image, stamp in zip(
                data["camera_names"], data["focal_px"], data["camera_center_m"], data["camera_axes_in_plate"],
                data.get("projection_sigma_px", zeros), data.get("focal_sigma_px", zeros), rgb,
                data["captured_s"], strict=True)
        )
    validate_pair(frames)
    return frames


class CameraCheckpoints:
    """Record or replay ordered RGB requests at the same simulated checkpoints."""

    def __init__(self, directory, *, replay=False):
        self.directory = Path(directory)
        self.replay = replay
        self.count = 0
        if not replay:
            self.directory.mkdir(parents=True)

    def capture(self, now_s, names, acquire):
        path = self.directory / f"{self.count:06d}.npz"
        if self.replay:
            if not path.is_file():
                raise RuntimeError(f"No recorded camera checkpoint {self.count}")
            frames = load_capture(path)
        else:
            frames = acquire()
        if tuple(view.camera.name for view in frames) != tuple(names) or any(
                view.captured_s is None or abs(view.captured_s-now_s) > 1e-7 for view in frames):
            raise RuntimeError(f"Camera checkpoint {self.count} disagrees with requested views or time")
        if not self.replay:
            save_capture(path, frames)
        self.count += 1
        return frames

    def finish(self):
        if self.replay and (self.directory / f"{self.count:06d}.npz").exists():
            raise RuntimeError("Assembly finished before consuming all recorded camera checkpoints")
