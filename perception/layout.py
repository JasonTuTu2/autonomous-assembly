"""Fit color-separated upright 2x4 bricks from two calibrated RGB images."""
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from perception.camera import validate_pair
from planning.sequence import dependencies
from planning.structure import Brick, HEIGHT, PITCH, PLATE_HALF, Target, yaw_matrix
from simulation.brick import LENGTH, WIDTH, STUD_HEIGHT, STUD_RADIUS, STUD_XY

# Red, blue, yellow, magenta and cyan. The demo uses a neutral plate and table.
PALETTE = np.array([[1, 0, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
BODY_POINTS = np.array(list(product((-LENGTH/2, LENGTH/2), (-WIDTH/2, WIDTH/2),
                                    (0, HEIGHT))))
angles = np.linspace(0, 2*np.pi, 64, endpoint=False)
rim = STUD_RADIUS * np.column_stack((np.cos(angles), np.sin(angles)))
stud_xy = (STUD_XY[:, None, :] + rim).reshape(-1, 2)
POINTS = np.concatenate([BODY_POINTS, np.column_stack(
    (stud_xy, np.full(len(stud_xy), HEIGHT + STUD_HEIGHT)))])
GRID = tuple(Brick(x, y, layer, yaw)
             for yaw in (0, 90)
             for x in range(-PLATE_HALF + (2 if yaw == 0 else 1),
                            PLATE_HALF - (2 if yaw == 0 else 1) + 1)
             for y in range(-PLATE_HALF + (1 if yaw == 0 else 2),
                            PLATE_HALF - (1 if yaw == 0 else 2) + 1)
             for layer in range(5))
GRID_POSES = np.array([(b.x*PITCH, b.y*PITCH, b.layer*HEIGHT, b.yaw) for b in GRID])
GRID_POINTS = np.stack([POINTS @ yaw_matrix(p[3]).T + p[:3] for p in GRID_POSES])
OUTWARD = np.array([-1, -1, 1, 1])
SUPPORT_DIRECTIONS = np.column_stack((np.cos(np.arange(12)*np.pi/6),
                                      np.sin(np.arange(12)*np.pi/6)))


@dataclass(frozen=True)
class Estimate:
    color: int
    brick: Brick
    position: np.ndarray
    yaw: float
    rms_pixels: float | None
    position_sigma_mm: float | None = None
    yaw_sigma_deg: float | None = None


def color_labels(rgb):
    rgb = rgb.astype(float)
    low = rgb.min(axis=2)
    span = rgb.max(axis=2) - low
    chroma = (rgb - low[..., None]) / np.maximum(span[..., None], 1)
    labels = np.argmin(np.sum((chroma[..., None, :] - PALETTE)**2, axis=-1), axis=2)
    return np.where(span >= 45, labels, -1)


def boxes(rgb):
    """Return one tight bounding box per visible palette color."""
    labels = color_labels(rgb)
    result = {}
    for color in range(len(PALETTE)):
        rows, cols = np.where(labels == color)
        if len(rows) >= 40:
            result[color] = np.array([cols.min(), rows.min(), cols.max(), rows.max()])
    return result


def bounds(camera, points):
    pixels = camera.project(points)
    return np.concatenate((pixels.min(axis=-2), pixels.max(axis=-2)), axis=-1)


def grid_scores(predictions, observed):
    errors = predictions - observed
    outward = errors * OUTWARD
    clipped = np.argmax(outward, axis=-1, keepdims=True)
    ignored = (np.arange(4) == clipped) & (outward > 2)
    scores = np.sqrt(np.mean(np.where(ignored, 0, errors)**2, axis=(1, 2)))
    return scores, ignored


def refine(cameras, observed, best, ignored, identifier):
    def residual(pose):
        points = POINTS @ yaw_matrix(pose[3]).T + pose[:3]
        errors = np.stack([bounds(camera, points) for camera in cameras]) - observed
        return errors[~ignored]

    scale = np.array([.008, .008, .0096, 90])
    fit = least_squares(residual, GRID_POSES[best], x_scale=scale)
    rms = np.sqrt(np.mean(fit.fun**2))
    _, singular, directions = np.linalg.svd(fit.jac * scale, full_matrices=False)
    position_sigma = yaw_sigma = None
    if len(singular) == 4 and singular[-1] > singular[0]*1e-6:
        # Local pixel-noise uncertainty with fixed camera calibration.
        inverse = directions.T / singular
        sigma = np.linalg.norm(inverse, axis=1) * scale * max(.5, rms)
        position_sigma = float(np.linalg.norm(sigma[:3])*1000)
        yaw_sigma = float(sigma[3])
    return Estimate(identifier, GRID[best], fit.x[:3], fit.x[3] % 180,
                    rms, position_sigma, yaw_sigma)


def locate_color(frames, color, seed, *, occlusions=None):
    """Refine a held brick near a commanded plate-relative XYZ and yaw."""
    validate_pair(frames)
    observations = [(f.camera, observed[color]) for f in frames
                    if color in (observed := boxes(f.rgb))]
    if len(observations) < 2:
        raise ValueError("Held brick is visible in fewer than two cameras")
    cameras, observed = zip(*observations)
    observed = np.stack(observed)

    def errors(pose):
        shape = POINTS @ yaw_matrix(pose[3]).T + pose[:3]
        return np.stack([bounds(camera, shape) for camera in cameras])-observed

    outward = errors(seed) * OUTWARD
    ignored = (np.arange(4) == np.argmax(outward, axis=1, keepdims=True)) & (outward > 3)

    radius = np.array([.006, .006, .006, 15.])
    def solve(hidden):
        fit = least_squares(lambda pose: errors(pose)[~hidden], seed,
                            bounds=(seed-radius, seed+radius),
                            x_scale=[.008, .008, .0096, 90], loss="soft_l1")
        rms = np.sqrt(np.mean(fit.fun**2))
        valid = fit.success and rms <= 2 and np.all(abs(fit.x-seed) <= .99*radius)
        return fit.x, rms, valid

    pose, rms, valid = solve(ignored)
    if valid and np.linalg.norm(pose[:2]-seed[:2]) <= .002:
        return pose

    # At a poor seed the wrong edge can look clipped. Try each visibility
    # hypothesis and validate the clipping direction at the fitted pose.
    candidates = []
    for edges in product(range(-1, 4), repeat=len(cameras)):
        hidden = np.arange(4) == np.array(edges)[:, None]
        pose, error, valid = solve(hidden)
        clipped = (errors(pose)*OUTWARD)[hidden]
        if valid and np.all(clipped > 3):
            score = error + .15*len(clipped) + .02*clipped.sum()
            if occlusions is not None:
                predicted = errors(pose) + observed
                for camera, edge, full, visible in zip(cameras, edges, predicted, observed, strict=True):
                    if edge >= 0:
                        score += .35*(1-clipped_region_support(occlusions[camera.name], edge, full, visible))
            candidates.append((score, pose))
    if not candidates:
        raise ValueError(f"Held brick pose did not converge ({rms:.2f} px RMS)")
    candidates.sort(key=lambda candidate: candidate[0])
    score, pose = candidates[0]
    if any(other-score < .15 and np.linalg.norm(alternative[:3]-pose[:3]) > .00075
           for other, alternative in candidates[1:]):
        raise ValueError("Held brick visibility is ambiguous")
    return pose


def locate_color_from_pairs(frames, color, seed, *, occlusions=None):
    """Use a two-view fit when an extra view gives a clipped outline."""
    validate_pair(frames)
    poses = []
    for pair in combinations(frames, 2):
        if pair[0].camera.name == pair[1].camera.name:
            continue
        try:
            pose = locate_color(pair, color, seed, occlusions=occlusions)
        except ValueError:
            continue
        if np.linalg.norm(pose[:3]-seed[:3]) <= .003:
            poses.append(pose)
    if not poses or any(np.linalg.norm(a[:3]-b[:3]) > .0008
                         or abs((a[3]-b[3]+90) % 180-90) > 3.
                         for a, b in combinations(poses, 2)):
        raise ValueError("No consistent nearby held-brick pose from camera pairs")
    return np.median(poses, axis=0)


def refine_brick_shape(frames, color, pose, *, tilt_prior=(0., 0.)):
    """Refine a color-separated brick pose using multiple image directions."""
    directions = SUPPORT_DIRECTIONS.T
    cameras, observed = [], []
    for view in frames:
        y, x = np.nonzero(color_labels(view.rgb) == color)
        if len(x) >= 40:
            observed.append((np.column_stack((x, y)) @ directions).max(axis=0))
            cameras.append(view.camera)
    if len(cameras) < 2:
        return pose
    observed = np.stack(observed)

    def residual(parameters):
        rotation = Rotation.from_euler("ZYX", parameters[[3, 5, 4]], degrees=True)
        points = rotation.apply(POINTS) + parameters[:3]
        return np.stack([(camera.project(points) @ directions).max(axis=0)
                         for camera in cameras])-observed

    start = np.r_[pose, 0., 0.]
    visible = residual(start) <= 2.5
    if np.count_nonzero(visible) < 12:
        return pose
    limit = np.array([.001, .001, .001, 2., 4., 4.])
    fit = least_squares(lambda q: np.r_[residual(q)[visible], .15*(q[4:]-tilt_prior)],
                        start, bounds=(start-limit, start+limit),
                        x_scale=[.001, .001, .001, 2., 2., 2.], loss="soft_l1")
    if (not fit.success or np.any(np.abs(fit.x-start) > .99*limit)
            or np.sqrt(np.mean(residual(fit.x)[visible]**2)) > 1.3):
        return pose
    return fit.x[:4]


def clipped_region_support(occlusion, edge, full, visible):
    """Fraction of the missing box strip covered by the projected robot."""
    strip = full.copy()
    strip[(edge+2) % 4] = visible[edge]
    height, width = occlusion.shape
    x0, y0, x1, y1 = np.rint(strip).astype(int)
    left, right = np.clip([x0, x1+1], 0, width)
    top, bottom = np.clip([y0, y1+1], 0, height)
    region = occlusion[top:bottom, left:right]
    return float(region.mean()) if region.size else 0.


def locate_color_centre(frames, color, *, near=None):
    """Estimate the center of a visible color region for coarse lift checks."""
    validate_pair(frames)
    rays, origins = [], []
    for view in frames:
        camera = view.camera
        image = view.rgb
        origin = np.zeros(2, dtype=int)
        if near is not None:
            try:
                pixel = camera.project(near)
            except ValueError:
                continue
            size = [camera.width, camera.height]
            origin = np.clip(np.floor(pixel-96).astype(int), 0, size)
            right, bottom = np.clip(np.ceil(pixel+96).astype(int), 0, size)
            image = image[origin[1]:bottom, origin[0]:right]
            if not image.size:
                continue
        box = boxes(image).get(color)
        if box is None:
            continue
        principal = (np.array([camera.width, camera.height])-1)/2
        pixel = (box[:2]+box[2:])/2 + origin
        ray = camera.axes @ np.r_[(pixel-principal)/camera.focal, 1.]
        ray /= np.linalg.norm(ray)
        rays.append(np.eye(3)-np.outer(ray, ray))
        origins.append(camera.center)
    if len(rays) < 2:
        raise ValueError("Lift confirmation needs two visible views")
    lhs = np.concatenate(rays)
    rhs = np.concatenate([projector @ origin for projector, origin in zip(rays, origins)])
    point, _, rank, _ = np.linalg.lstsq(lhs, rhs, rcond=None)
    errors = (lhs @ point-rhs).reshape(-1, 3)
    if rank != 3 or np.max(np.linalg.norm(errors, axis=1)) > .008:
        raise ValueError("Camera rays disagree on the lifted brick")
    for view in frames:
        view.camera.project(point)
    return point


def recover(frames):
    """Return a supported grid target and continuous per-color estimates."""
    if len(frames) != 2 or len({f.camera.name for f in frames}) != 2:
        raise ValueError("Both calibrated camera views are required")
    if any(f.rgb.shape != (f.camera.height, f.camera.width, 3) or
           f.rgb.dtype != np.uint8 for f in frames):
        raise ValueError("Expected calibrated uint8 RGB images")
    validate_pair(frames)
    observations = [boxes(f.rgb) for f in frames]
    if not observations[0] or observations[0].keys() != observations[1].keys():
        raise ValueError("Both cameras must see the same nonempty set of brick colors")
    predictions = np.stack([bounds(f.camera, GRID_POINTS) for f in frames], axis=1)
    estimates = []
    for color in observations[0]:
        observed = np.stack([view[color] for view in observations])
        scores, ignored = grid_scores(predictions, observed)
        best, alternate = np.argsort(scores)[:2]
        if scores[best] > 4 or scores[alternate] - scores[best] < 2:
            raise ValueError(f"Color {color} has no clear two-view grid match")
        estimates.append(refine([f.camera for f in frames], observed, best, ignored[best], color))
    target = Target(tuple(estimate.brick for estimate in estimates))
    dependencies(target)
    return target, tuple(estimates)
