"""The boundary between the live MuJoCo editor and the grid planner."""
from dataclasses import dataclass

import mujoco
import numpy as np

from planning.structure import Brick, HEIGHT, Target, frame
from planning.sequence import dependencies
from simulation.editor import NAMES


@dataclass
class Snapshot:
    target: Target
    poses: dict
    welds: tuple
    plate: np.ndarray
    measured: dict[str, Brick]


def plate_frame(data):
    base = data.body("plate")
    rotation = base.xmat.reshape(3, 3)
    return frame(base.xpos + HEIGHT*rotation[:, 2], rotation)


def extract(editor, *, require_connections=False):
    """Read only active IDs from the editor. Wait up to 0.5 s for settling."""
    if editor.held is not None or not editor.placed:
        raise ValueError("Release at least one brick first")
    ids = sorted(editor.placed)
    quiet = 0.
    dt = editor.model.opt.timestep
    for _ in range(round(.5/dt)):
        editor.tick()
        speeds = editor.data.qvel.reshape(-1, 6)[ids]
        if (np.linalg.norm(speeds[:, :3], axis=1).max() < .001 and
                np.linalg.norm(speeds[:, 3:], axis=1).max() < .02):
            quiet += dt
            if quiet >= .04:
                break
        else:
            quiet = 0.
    else:
        raise ValueError("Target did not settle within 0.5 s")
    mujoco.mj_forward(editor.model, editor.data)
    plate = plate_frame(editor.data)
    poses = {}
    measured = {}
    for i in ids:
        name = NAMES[i]
        if require_connections and not editor.attached(i):
            raise ValueError(f"{name} is loose. Pick it up and press it into place.")
        body = editor.data.body(name)
        pose = frame(body.xpos, body.xmat.reshape(3, 3))
        poses[name] = pose
        measured[name] = Brick.measure(pose, plate)
    # Free drops are valid design geometry after settling. They do not
    # create simulated welds or bypass the robot's physical press checks.
    target = Target(tuple(measured.values()))
    dependencies(target)
    welds = tuple((editor.model.body(a).name, editor.model.body(b).name, count)
                  for edge, count in editor.links.held.items()
                  for a, b in [editor.links.pairs[edge]])
    return Snapshot(target, poses, welds, plate, measured)
