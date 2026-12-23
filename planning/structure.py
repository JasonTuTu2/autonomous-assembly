"""Grid geometry for upright 2x4 bricks. No simulator or robot dependencies."""
from dataclasses import asdict, dataclass
import json

import numpy as np

PLATE_HALF = 4
PITCH = .008
HEIGHT = .0096
POSITION_TOL = .0004
ANGLE_TOL = np.deg2rad(1.)


def frame(position, rotation):
    """Rigid transform from local coordinates to world coordinates."""
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    if (not np.isfinite(pose).all() or
            not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1)):
        raise ValueError("Invalid rigid pose")
    return pose


def yaw_matrix(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def cells(x, y, turn):
    """Indices of occupied studs, whose centres lie at (i+0.5, j+0.5)."""
    w, h = (1, 2) if turn else (2, 1)
    return {(i, j) for i in range(x-w, x+w) for j in range(y-h, y+h)}


@dataclass(frozen=True, order=True)
class Brick:
    x: int
    y: int
    layer: int
    yaw: int

    def __post_init__(self):
        if any(type(v) is not int for v in (self.x, self.y, self.layer, self.yaw)):
            raise ValueError("Expected integer grid coordinates and yaw")
        if self.yaw not in (0, 90) or not 0 <= self.layer < 5:
            raise ValueError("Expected a 0 or 90 degree brick on layers 0-4")
        if not self.fits(PLATE_HALF):
            raise ValueError("Brick outside the 8x8 target plate")

    @property
    def footprint(self):
        return cells(self.x, self.y, self.yaw//90)

    def fits(self, half_width):
        return all(-half_width <= v < half_width for xy in self.footprint for v in xy)

    def world_pose(self, plate):
        """Both origins refer to mating surfaces, excluding stud height."""
        return plate @ frame([self.x*PITCH, self.y*PITCH, self.layer*HEIGHT],
                             yaw_matrix(self.yaw))

    @classmethod
    def measure(cls, world, plate):
        local = np.linalg.inv(plate) @ world
        rotation = local[:3, :3]
        xyz = local[:3, 3]
        scale = np.array([PITCH, PITCH, HEIGHT])
        grid = np.rint(xyz/scale)
        if not np.isfinite(local).all() or np.linalg.norm(xyz-grid*scale) > POSITION_TOL:
            raise ValueError("Brick is off the stud grid")
        # A 2x4 is symmetric under a half turn. Check the full rotation,
        # including tilt, against the nearest upright quarter turn.
        yaw = 90 * round(np.arctan2(rotation[1, 0], rotation[0, 0]) / (np.pi/2))
        cosine = (np.trace(yaw_matrix(yaw).T @ rotation)-1)/2
        if cosine < np.cos(ANGLE_TOL):
            raise ValueError("Brick tilted or rotated outside the 1 degree tolerance")
        return cls(*map(int, grid), yaw % 180)


@dataclass(frozen=True)
class Target:
    bricks: tuple[Brick, ...]

    def __post_init__(self):
        if not 1 <= len(self.bricks) <= 5:
            raise ValueError("Target requires one to five bricks")
        occupied = set()
        for brick in self.bricks:
            voxels = {(i, j, brick.layer) for i, j in brick.footprint}
            if voxels & occupied:
                raise ValueError("Overlapping bricks in the same layer")
            occupied.update(voxels)
        # Discard placement history. Canonical IDs are indices in this tuple.
        object.__setattr__(self, "bricks", tuple(sorted(self.bricks)))

    def dumps(self):
        return json.dumps({"format": "2x4-grid-v1", "bricks": [asdict(b) for b in self.bricks]},
                          indent=2)

    @classmethod
    def loads(cls, text):
        obj = json.loads(text)
        if (not isinstance(obj, dict) or obj.get("format") != "2x4-grid-v1"
                or not isinstance(obj.get("bricks"), list)):
            raise ValueError("Expected a Phase 3 grid target")
        try:
            return cls(tuple(Brick(**row) for row in obj["bricks"]))
        except TypeError as exc:
            raise ValueError("Malformed brick record") from exc
