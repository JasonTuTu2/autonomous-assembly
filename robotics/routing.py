"""Plan an empty-handed approach around objects in the measured workcell."""
import mujoco
import numpy as np

from robotics.controller import trajectory
from robotics.recovery import Fault, Issue


def clear(trial, path, *, allow_pick=False, carried=False):
    m = trial.sim.model
    probe = mujoco.MjData(m)
    probe.qpos[:] = trial.sim.data.qpos
    if carried:
        data = trial.sim.data
        hand = data.body("gripper")
        axes = hand.xmat.reshape(3, 3)
        brick = data.body(trial.active)
        offset = axes.T @ (brick.xpos-hand.xpos)
        rotation = axes.T @ brick.xmat.reshape(3, 3)
        joint = int(m.body(trial.active).jntadr[0])
        address = int(m.jnt_qposadr[joint])
    for q in [*path[::10], path[-1]]:
        probe.qpos[trial.robot.qpos_indices] = q
        if carried:
            hand_pose = trial.kin.forward(q[:5], np.eye(4))
            probe.qpos[address:address+3] = hand_pose[:3, 3]+hand_pose[:3, :3] @ offset
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, (hand_pose[:3, :3] @ rotation).ravel())
            probe.qpos[address+3:address+7] = quaternion
        mujoco.mj_fwdPosition(m, probe)
        for a, b in m.geom_bodyid[probe.contact.geom]:
            if (allow_pick or carried) and trial.active in (a, b) and trial.fingers.intersection((a, b)):
                continue
            if (a not in trial.bench or b not in trial.bench
                    or carried and trial.active in (a, b)):
                return False
    return True


def approach(trial, goal, source, roll):
    """Prefer the original trajectory, then screen elevated and lateral detours."""
    r = trial.robot
    start = trial.sim.data.ctrl.copy()
    direct = trajectory(start, goal, r.dt)
    if clear(trial, direct):
        return direct
    failure = Fault(Issue.COLLISION, "Direct approach obstructed")
    for dx, dy, height in [(0, 0, .21), (0, -.06, .19), (.045, 0, .19),
                            (-.045, 0, .19), (0, .055, .19)]:
        try:
            point = np.r_[source + [dx, dy], height]
            via = np.r_[trial.kin.vertical(point, start[:5], roll), goal[5]]
        except ValueError:
            continue
        route = np.vstack((trajectory(start, via, r.dt), trajectory(via, goal, r.dt)))
        if clear(trial, route):
            trial.recovery.retry(trial, failure, "divert through a clear approach waypoint")
            return route
    # With the wrist extended, pan clear before folding the arm.
    for pan in (-.5, .5):
        away, folded = start.copy(), goal.copy()
        away[0] = folded[0] = pan
        route = np.vstack([trajectory(a, b, r.dt) for a, b in
                           [(start, away), (away, folded), (folded, goal)]])
        if clear(trial, route):
            trial.recovery.retry(trial, failure, "pan around obstruction before folding")
            return route
    raise Fault(Issue.COLLISION, "All sampled pickup routes blocked")
