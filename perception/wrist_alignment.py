"""Fit visible brick edges in calibrated RGB images."""
import numpy as np
from scipy.ndimage import distance_transform_edt, label, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from perception.layout import BODY_POINTS, POINTS, color_labels

DIRECTIONS = np.stack([np.cos(np.arange(48)*np.pi/24),
                       np.sin(np.arange(48)*np.pi/24)])


def outline_residual(camera, pixels, seed):
    """Retain outline directions near an observed edge."""
    observed = (pixels @ DIRECTIONS).max(axis=0)

    def residual(pose):
        axes = Rotation.from_euler("ZYX", pose[3:], degrees=True)
        extent = (camera.project(axes.apply(POINTS) + pose[:3]*.001) @ DIRECTIONS).max(axis=0)
        return extent-observed-.25  # compensate for pixel sampling at silhouette edges

    retained = residual(seed) < 5
    if retained.sum() < 24 or np.linalg.matrix_rank(DIRECTIONS[:, retained]) != 2:
        raise ValueError("Insufficient visible wrist outline")
    return lambda pose: residual(pose)[retained]


def fit_outline(camera, pixels, seed):
    """Fit the visible extent of a known 2x4 shape near a metric pose prior."""
    residual = outline_residual(camera, pixels, seed)
    bounds = np.array([1., 1., 1., 3., 5., 5.])
    # The prior regularizes occluded silhouette directions and the single-view range.
    weights = np.array([.8, .8, .8, .5, .4, .4])
    fit = least_squares(lambda delta: np.r_[residual(seed+delta), weights*delta],
                        np.zeros(6), bounds=(-bounds, bounds), loss="soft_l1")
    rms = np.sqrt(np.mean(residual(seed+fit.x)**2))
    if not fit.success or rms > 2.8 or np.any(abs(fit.x) > .995*bounds):
        raise ValueError(f"Wrist outline fit is uncertain ({rms:.2f} px RMS)")
    return seed+fit.x, float(rms)


def support_residual(camera, mask, seed, *, minimum_edges=3):
    """Use straight body edges that remain visible around the held brick and plate studs."""
    def project(points, pose):
        axes = Rotation.from_euler("ZYX", pose[3:], degrees=True)
        return camera.project(axes.apply(points) + pose[:3]*.001)

    corners = project(BODY_POINTS, seed)
    hull = ConvexHull(corners).vertices
    edge_start = BODY_POINTS[hull]
    edge_end = BODY_POINTS[np.roll(hull, -1)]
    u = np.linspace(.08, .92, 24)[None, :, None]
    edges = edge_start[:, None, :]*(1-u) + edge_end[:, None, :]*u
    pixels = project(edges, seed)
    tangents = pixels[:, -1]-pixels[:, 0]
    inward = tangents[:, ::-1]*[-1, 1]
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    signed = distance_transform_edt(mask)-distance_transform_edt(~mask)
    signed -= .5*np.sign(signed)

    def sample(pixels):
        return map_coordinates(signed, pixels[..., ::-1].reshape(-1, 2).T,
                               order=1, mode="nearest").reshape(pixels.shape[:-1])

    # An occluded edge, or one extended by a stud, has no nearby inside/outside transition.
    visible = ((sample(pixels+3*inward[:, None, :]) > 0)
               & (sample(pixels-3*inward[:, None, :]) < 0))
    if np.count_nonzero(visible.sum(axis=1) >= 6) < minimum_edges:
        raise ValueError("Too few visible lower brick edges")
    points = edges[visible]
    return lambda pose: sample(project(points, pose))


def fit_support(camera, mask, seed):
    residual = support_residual(camera, mask, seed)
    limit = np.array([.8, .8, .5, 3., 2., 2.])
    weights = np.array([1.5, 1.5, 2.5, .8, .7, .7])

    fit = least_squares(lambda delta: np.r_[residual(seed+delta), weights*delta], np.zeros(6),
                        bounds=(-limit, limit), loss="soft_l1")
    rms = np.sqrt(np.mean(residual(seed+fit.x)**2))
    if not fit.success or rms > 1. or np.any(abs(fit.x) > .995*limit):
        raise ValueError(f"Wrist support edge fit is uncertain ({rms:.2f} px RMS)")
    return seed+fit.x, float(rms)


def fit_body_edges(views, seed, *, tolerance_mm, tolerance_deg):
    """Fit XYZ in mm and yaw from visible straight edges of an upright brick."""
    limit = 2*np.array([tolerance_mm]*3 + [tolerance_deg])
    pose, _ = solve_body_edges(views, np.r_[seed, 0., 0.], limit)
    return pose[:4]


def fit_settled_pose(views, seed):
    """Fit plate-relative XYZ in mm and yaw, pitch and roll in degrees."""
    return solve_body_edges(views, np.r_[seed, 0., 0.], np.array([1., 1., 1., 2., 4., 4.]))


def solve_body_edges(views, seed, limit):
    observations = []
    for camera, mask in views:
        if mask.sum() < 40:
            continue
        try:
            residual = support_residual(camera, mask, seed, minimum_edges=2)
        except ValueError:
            continue
        observations.append((camera.name, residual))
    if len({name for name, _ in observations}) < 2:
        raise ValueError("Too few cameras see straight body edges")

    def pose_at(delta):
        pose = seed.copy()
        pose[:len(delta)] += delta
        return pose

    def residuals(delta):
        pose = pose_at(delta)
        return [residual(pose) for _, residual in observations]

    fit = least_squares(lambda delta: np.concatenate(residuals(delta)), np.zeros(len(limit)),
                        bounds=(-limit, limit), x_scale=limit, loss="soft_l1")
    singular = np.linalg.svd(fit.jac*limit, compute_uv=False)
    if singular[-1] < .02*singular[0] or singular[-1] < 1:
        raise ValueError("Visible body edges do not constrain the pose")
    rms = {}
    for (name, _), errors in zip(observations, residuals(fit.x), strict=True):
        rms[name] = float(np.sqrt(np.mean(errors**2)))
        if rms[name] > 1.:
            raise ValueError(f"Body edges in {name} disagree with the fitted pose")
    if not fit.success or np.any(abs(fit.x) >= .995*limit):
        raise ValueError("Body edge fit reached the placement search limit")
    return pose_at(fit.x), rms


def fit_pair(view, held_color, support_color, held_seed, support_seed):
    """Both poses share one exposure, with XYZ in mm and ZYX angles in degrees."""
    labels = color_labels(view.rgb)
    rows, cols = np.nonzero(labels == held_color)
    support_mask = labels == support_color
    if len(rows) < 150 or support_mask.sum() < 150:
        raise ValueError("Both bricks must be visible in the low wrist image")
    return (fit_outline(view.camera, np.column_stack((cols, rows)), held_seed),
            fit_support(view.camera, support_mask, support_seed))


def fit_faces(views, held_color, held_seed, *, support_color=None, support_seed=None, single_view=False):
    """Fit one pose per brick against the wrist images, with XYZ in mm."""
    required = 1 if single_view else 2
    if len(views) != required or len({view.camera.name for view in views}) != required:
        raise ValueError(f"Expected {required} distinct wrist view(s)")
    held_errors, support_errors = [], []
    for view in views:
        labels = color_labels(view.rgb)
        components, _ = label(labels == held_color)
        areas = np.bincount(components.ravel())
        areas[0] = 0
        # Small blended patches at the boundary between other bricks can mimic the held color.
        rows, cols = np.nonzero(areas[components] >= 24)
        if len(rows) < 150:
            raise ValueError(f"Held brick is obscured in {view.camera.name}")
        held_errors.append(outline_residual(view.camera, np.column_stack((cols, rows)), held_seed))
        if support_color is not None:
            mask = labels == support_color
            if mask.sum() < 150:
                raise ValueError(f"Supporting brick is obscured in {view.camera.name}")
            support_errors.append(support_residual(view.camera, mask, support_seed, minimum_edges=2))

    def solve(errors, seed, bounds, weights, max_rms):
        def residual(delta):
            return np.concatenate([*(error(seed+delta) for error in errors), weights*delta])

        fit = least_squares(residual, np.zeros(6), bounds=(-bounds, bounds), loss="soft_l1")
        pose = seed+fit.x
        rms = [float(np.sqrt(np.mean(error(pose)**2))) for error in errors]
        if not fit.success or max(rms) > max_rms or np.any(abs(fit.x) > .995*bounds):
            raise ValueError(f"Wrist face views could not agree ({max(rms):.2f} px RMS)")
        return pose, rms

    held = solve(held_errors, held_seed, np.array([1., 1., 1., 3., 5., 5.]),
                 [.8, .8, .8, .5, .4, .4], 2.5)
    support = None
    if support_errors:
        support = solve(support_errors, support_seed, np.array([.8, .8, .65, 3., 2., 2.]),
                        [1.5, 1.5, 2.5, .8, .7, .7], 1.3)
    return held, support
