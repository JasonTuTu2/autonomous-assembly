"""Reproducible initial conditions, separate from the recovery policy."""
import mujoco
import numpy as np

from planning.structure import Brick, Target
from robotics.assembly import Assembly


def obstacle_scene():
    return Assembly(obstacles=[((.31, .048, .042), (.01, .012, .042))])


def tower_scene():
    target = Target((Brick(0, 0, 0, 90), Brick(0, 0, 1, 90)))
    return Assembly([(0, 0, 0), (0, 0, 1)], target=target)


def scattered_checkpoint(trial):
    """Only initialize at reset. The saved progress is stale after a collapse."""
    d = trial.sim.data
    if d.time or trial.phase != "ready":
        raise ValueError("Checkpoint requires a fresh simulation")
    trial.completed = 2
    for name, x, angle in [("part0", .19, 0), ("part1", .245, 155)]:
        a = np.deg2rad(angle)/2
        d.joint(name).qpos[:] = [x, .075, .002, np.cos(a), 0, 0, np.sin(a)]
    mujoco.mj_forward(trial.sim.model, d)
