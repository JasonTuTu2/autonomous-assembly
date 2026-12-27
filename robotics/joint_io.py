"""Joint input and output in controller radians, in kinematic order."""
from typing import Protocol

import numpy as np


JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class JointIO(Protocol):
    @property
    def positions(self) -> np.ndarray: ...

    @property
    def targets(self) -> np.ndarray: ...

    def write_targets(self, targets: np.ndarray) -> None: ...


class SimJointIO:
    def __init__(self, sim, position_indices):
        self.sim = sim
        self.position_indices = position_indices

    @property
    def positions(self):
        return self.sim.data.qpos[self.position_indices]

    @property
    def targets(self):
        return self.sim.data.ctrl.copy()

    def write_targets(self, targets):
        self.sim.data.ctrl[:] = targets
