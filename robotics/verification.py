"""Independent, permutation-invariant replica check in the plate frame."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from planning.sequence import dependencies
from planning.structure import Brick, Target
from planning.structure import frame, yaw_matrix
from robotics.recovery import Fault, Issue
from simulation.target import plate_frame


@dataclass(frozen=True)
class Tolerance:
    mm: float = .5
    degrees: float = 1.

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in (self.mm, self.degrees)):
            raise ValueError("Expected positive finite tolerances")


@dataclass(frozen=True)
class Result:
    mm: float
    horizontal_mm: float
    degrees: float
    reason: str


def compare(target, observed, edges, tolerance=Tolerance()):
    """observed maps arbitrary IDs to plate-relative poses. None denotes the plate."""
    if len(observed) != len(target.bricks):
        raise Fault(Issue.DISTURBED, "Wrong replica brick count")
    graph = dependencies(target)
    expected = [b.world_pose(np.eye(4)) for b in target.bricks]
    costs = {}
    for b, goal in zip(target.bricks, expected):
        for key, pose in observed.items():
            delta = (pose[:3, 3]-goal[:3, 3])*1000
            relative = goal[:3, :3].T @ pose[:3, :3]
            cosine = max((np.trace(relative @ yaw_matrix(y))-1)/2 for y in (0, 180))
            angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
            costs[b, key] = (np.linalg.norm(delta), np.linalg.norm(delta[:2]), angle)
    # At most 5! assignments. Minimize the worst normalized pose error.
    def score(keys):
        return max(max(costs[b,k][0]/tolerance.mm, costs[b,k][2]/tolerance.degrees)
                   for b, k in zip(target.bricks, keys))

    order = min(permutations(observed), key=score)
    match = dict(zip(order, target.bricks))
    errors = np.max([costs[b,k] for k,b in match.items()], axis=0)
    reason = ""
    if not np.isfinite(errors).all() or score(order) > 1:
        reason = f"Final pose error {errors[0]:.3f} mm, {errors[2]:.3f} deg"
    # Shared studs determine all potential supports. MuJoCo enforces only a
    # spanning forest to avoid redundant constraints, including on bridges.
    reached = {None}
    for a, b, studs in edges:
        if (a is not None and a not in match) or b not in match or a == b:
            reason = "Unknown replica connection"
            break
        if a is None:
            count = 8 if match[b].layer == 0 else 0
        else:
            count = graph[match[a]].get(match[b], 0) or graph[match[b]].get(match[a], 0)
        if not count or count != studs:
            reason = "Unexpected support or stud count"
            break
    else:
        for _ in order:
            for a, b, _ in edges:
                if a in reached or b in reached:
                    reached.update((a, b))
        if len(reached) != len(order)+1:
            reason = "Disconnected replica"
    return Result(*map(float, errors), reason)


def inspect(trial, count=None):
    d = trial.sim.data
    inverse = np.linalg.inv(plate_frame(d))
    poses = {}
    keys = trial.parts if count is None else {trial.sim.model.body(name).id for name in trial.names[:count]}
    target = trial.target if count is None else Target(tuple(Brick(*row) for row in trial.instructions[:count]))
    for key in keys:
        part = d.body(key)
        poses[key] = inverse @ frame(part.xpos, part.xmat.reshape(3, 3))
    edges = []
    for edge, (a, b) in trial.links.pairs.items():
        if not d.eq_active[edge]:
            continue
        included = b in keys and (a in keys or a == trial.plate)
        touches_replica = a == trial.plate or a in keys or b in keys
        if included or count is None and touches_replica:
            edges.append((None if a == trial.plate else a, b, trial.links.held.get(edge, 0)))
    return compare(target, poses, edges, trial.tolerance)


def confirm(trial):
    trial.phase = "stability"
    # Continue dynamics under gravity after retraction. Require a quiet final window.
    for i in range(5):
        yield from trial.advance(.05)
        trial.result = inspect(trial)
        if i >= 3:
            if trial.result.reason:
                raise Fault(Issue.DISTURBED, trial.result.reason)
            for key in trial.parts:
                velocity = trial.sim.data.body(key).cvel
                if not (np.linalg.norm(velocity[:3]) < .02 and np.linalg.norm(velocity[3:]) < .001):
                    raise Fault(Issue.DISTURBED, "Replica still moving")
    trial.error_mm = trial.result.mm
    trial.angle_deg = trial.result.degrees
