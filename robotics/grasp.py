"""Shared SO-101 top-down grasp geometry in metres and radians."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Grip:
    offset: float
    opening: float
    closed: float
    release: float
    carry_offset: float
    slip: float
    pickup_roll: float

    def direction(self, yaw):
        return np.array([1., 0.]) if yaw == 0 else np.array([0., np.sign(yaw)])

    def target_roll(self, degrees):
        return self.pickup_roll + (0. if degrees else -np.pi/2)

    def occupied_jaw(self, angle):
        """Check measured jaw position against the calibrated grasp envelope."""
        return max(-.005, self.closed - .075) <= angle <= self.opening - .012


GRIPS = {
    "width": Grip(.0035, .22, .035, .09, .002, .0015, 0.),
    "length": Grip(.0115, .35, .25, .30, .0098, .003, np.pi/2),
}
