"""Reproducible simulation perturbations for camera robustness checks."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import map_coordinates


@dataclass(frozen=True)
class Effects:
    noise: float = 0.
    exposure: float = 1.
    radial: float = 0.
    latency_s: float = 0.
    focal_error: float = 0.


def perturb(frames, effects, rng, *, missing=()):
    views = []
    for frame in frames:
        camera = frame.camera
        if camera.name in missing:
            continue
        image = frame.rgb.astype(float)
        if effects.radial:
            y, x = np.indices(image.shape[:2], dtype=float)
            cx, cy = (camera.width-1)/2, (camera.height-1)/2
            r2 = ((x-cx)/camera.focal)**2+((y-cy)/camera.focal)**2
            scale = 1+effects.radial*r2
            coordinates = [cy+(y-cy)*scale, cx+(x-cx)*scale]
            image = np.stack([map_coordinates(channel, coordinates, order=1, mode="nearest")
                              for channel in np.moveaxis(image, -1, 0)], axis=2)
        image = image*effects.exposure
        if effects.noise:
            image += rng.normal(0, effects.noise, image.shape)
        captured = frame.captured_s
        views.append(replace(frame, rgb=np.clip(image, 0, 255).astype(np.uint8),
                             camera=replace(camera, focal=camera.focal*(1+effects.focal_error)),
                             captured_s=None if captured is None else captured-effects.latency_s))
    return tuple(views)
