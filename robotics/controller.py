"""Actuator commands in radians. Call update before every physics step."""
from copy import copy

import numpy as np

from robotics.motion import check_path
from robotics.joint_io import JointIO, SimJointIO


def trajectory(start, goal, dt, speed=1., acceleration=4.):
    """Quintic blend with zero velocity and acceleration at both ends."""
    if not (0 < speed <= 2 and 0 < acceleration <= 8):
        raise ValueError("Invalid motion limits")
    delta = goal - start
    distance = np.max(abs(delta))
    # Peak derivatives of 10u³ - 15u⁴ + 6u⁵ on [0, 1].
    duration = max(1.875 * distance / speed, np.sqrt(5.774 * distance / acceleration))
    u = np.linspace(0, 1, max(1, int(np.ceil(duration / dt))) + 1)[1:, None]
    return start + delta * u**3 * (10 - 15*u + 6*u**2)


class Controller:
    def __init__(self, sim, collision_model=None):
        self.sim = sim
        self.collision_model = collision_model if collision_model is not None else sim.model
        self.allowed = set()
        self.gripping = False
        self.dt = sim.model.opt.timestep
        joints = sim.model.actuator_trnid[:, 0]
        self.qpos_indices = sim.model.jnt_qposadr[joints]
        self.joints: JointIO = SimJointIO(sim, self.qpos_indices)
        self.dof_indices = sim.model.jnt_dofadr[joints]
        self.limits = sim.model.jnt_range[joints]
        self.busy = False
        self.error = None

    @property
    def positions(self):
        return self.joints.positions

    def for_sim(self, sim):
        controller = copy(self)
        controller.sim = sim
        controller.joints = SimJointIO(sim, self.qpos_indices)
        return controller

    @property
    def velocities(self):
        return self.sim.data.qvel[self.dof_indices]

    def move(self, goal, speed=1.):
        goal = np.asarray(goal, dtype=float)
        low, high = self.limits.T
        if goal.shape != (6,) or not np.all((low <= goal) & (goal <= high)):
            raise ValueError("Expected six finite joint angles inside travel limits")
        path = trajectory(self.joints.targets, goal, self.dt, speed)
        self.start(path)

    def start(self, path):
        low, high = self.limits.T
        if path.ndim != 2 or path.shape[1] != 6 or not len(path) or not np.all(
                (low <= path) & (path <= high)):
            raise ValueError("Invalid trajectory")
        check_path(self.collision_model, path)
        self.goal = path[-1].copy()
        self.path = iter(path)
        self.deadline = self.sim.data.time + len(path)*self.dt + .75
        self.busy = True
        self.error = None

    def home(self):
        self.move(np.zeros(6))

    def stop(self, reason=None):
        self.joints.write_targets(self.positions.clip(*self.limits.T))
        self.busy = False
        self.error = reason

    def update(self, *, contact_check=None):
        if self.sim.paused or self.error:
            return
        d = self.sim.data
        unexpected = (contact_check() if contact_check is not None else
                      any(frozenset(c.geom) not in self.allowed for c in d.contact))
        if unexpected:
            self.stop("Unexpected contact")
            return
        if not self.busy:
            return
        count = 5 if self.gripping else 6
        target = next(self.path, None)
        if target is not None:
            self.joints.write_targets(target)
        elif (np.max(abs(self.positions[:count] - self.joints.targets[:count])) < .003
              and np.max(abs(self.velocities[:count])) < .02):
            self.busy = False
        elif d.time >= self.deadline:
            self.stop("Tracking timeout")
