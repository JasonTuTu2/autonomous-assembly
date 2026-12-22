"""Homogeneous transforms from the fixed base to the follower's gripper."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def transform(xyz, quat):
    matrix = np.eye(4)
    # MJCF stores w first and SciPy expects w last.
    matrix[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


class Kinematics:
    def __init__(self, model):
        self.bounds = model.jnt_range[:5].T.copy()
        self.links = []
        for body_id in model.jnt_bodyid[:5]:
            body = model.body(body_id)
            self.links.append(transform(body.pos, body.quat))
        site = model.site("gripperframe")
        self.site = transform(site.pos, site.quat)

    def forward(self, angles, tool=None):
        """All five hinges turn around local Z through their body's origin."""
        pose = np.eye(4)
        for link, angle in zip(self.links, angles, strict=True):
            pose = pose @ link
            c, s = np.cos(angle), np.sin(angle)
            pose[:3, :2] = pose[:3, :2] @ [[c, -s], [s, c]]
        return pose @ (self.site if tool is None else tool)


    def vertical(self, position, seed, yaw=0.):
        """Solve for gripper body origin, fingertips down and specified jaw yaw."""
        target = Rotation.from_euler("z", yaw).as_matrix()
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("Expected finite XYZ")

        def residual(q):
            pose = self.forward(q, np.eye(4))
            rotation = Rotation.from_matrix(target.T @ pose[:3, :3]).as_rotvec()
            # Scale angular errors by the approximately 10 cm wrist-to-tip length.
            return np.r_[pose[:3, 3] - position, .1 * rotation]

        for guess in (seed, [0, -.5, 1., 1., 0], [0, .5, -1., 1., 0]):
            result = least_squares(residual, np.clip(guess, *self.bounds),
                                   bounds=self.bounds, max_nfev=80, gtol=1e-11)
            if (result.success and np.linalg.norm(result.fun[:3]) < .0001
                    and np.linalg.norm(result.fun[3:]) < .0002):
                return result.x
        raise ValueError(f"No supported vertical solution at {position}")
