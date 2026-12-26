"""Reproducible simulation perturbations for camera robustness checks."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Effects:
    noise: float = 0.
    exposure: float = 1.
    radial: float = 0.
    latency_s: float = 0.
    focal_error: float = 0.
    mount_position_sigma_m: float = 0.
    mount_angle_sigma_deg: float = 0.
    blur_px: float = 0.
    light_gradient: float = 0.
    white_balance: tuple[float, float, float] = (1., 1., 1.)


def perturb(frames, effects, rng, *, missing=(), extra_delay=None):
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
        image = image*effects.exposure*np.asarray(effects.white_balance)
        if effects.light_gradient:
            gradient = np.linspace(-1., 1., camera.width)
            image *= 1+effects.light_gradient*gradient[None, :, None]
        if effects.blur_px:
            image = gaussian_filter(image, (effects.blur_px, effects.blur_px, 0.))
        if effects.noise:
            image += rng.normal(0, effects.noise, image.shape)
        captured = frame.captured_s
        center, axes = camera.center, camera.axes
        if effects.mount_position_sigma_m:
            center = center + rng.normal(0, effects.mount_position_sigma_m, 3)
        if effects.mount_angle_sigma_deg:
            rotate = Rotation.from_rotvec(np.deg2rad(rng.normal(0, effects.mount_angle_sigma_deg, 3)))
            axes = rotate.as_matrix() @ axes
        delay = effects.latency_s + (extra_delay or {}).get(camera.name, 0.)
        views.append(replace(frame, rgb=np.clip(image, 0, 255).astype(np.uint8),
                             camera=replace(camera, focal=camera.focal*(1+effects.focal_error),
                                            center=center, axes=axes),
                             captured_s=None if captured is None else captured-delay))
    return tuple(views)
