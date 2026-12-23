"""Sample proposed poses in private MuJoCo data before execution."""
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline



def check_path(model, path, stride=10):
    data = mujoco.MjData(model)
    for q in [*path[::stride], path[-1]]:
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        if data.ncon:
            raise ValueError("Robot collision along proposed path")


def straight(kinematics, start, xyz, dt, speed=.055, *, end_yaw=None):
    """Move a vertically oriented wrist along a line with eased endpoints."""
    origin = kinematics.forward(start[:5], np.eye(4))
    if np.linalg.norm(origin[:3, 2] - [0, 0, 1]) > .004:
        raise ValueError("Start with a vertical gripper")
    yaw = np.arctan2(origin[1, 0], origin[0, 0])
    if abs(yaw) < 1e-6:
        yaw = 0.
    p = origin[:3, 3]
    distance = np.linalg.norm(xyz - p)
    if not 0 < speed <= .12:
        raise ValueError("Cartesian speed must be in (0, 0.12] m/s")
    # Use previous solution as the next seed to stay on one IK branch.
    knots = np.linspace(0, 1, max(4, int(np.ceil(distance/.01))+1))
    angles = [start[:5]]
    for u in knots[1:]:
        orientation = yaw if end_yaw is None else yaw + u*(end_yaw-yaw)
        angles.append(kinematics.vertical(p + u*(xyz-p), angles[-1], yaw=orientation))
    spline = CubicSpline(knots, angles)
    duration = max(.2, 1.875*distance/speed)
    for _ in range(6):
        t = np.linspace(0, 1, int(np.ceil(duration/dt))+1)
        q = spline(t**3*(10 - 15*t + 6*t**2))
        v = np.diff(q, axis=0)/dt
        scale = max(abs(v).max(), np.sqrt(abs(np.diff(v, axis=0)).max()/dt/4))
        if scale <= 1:
            return np.column_stack((q[1:], np.full(len(q)-1, start[5])))
        duration *= 1.02*scale
    raise ValueError("Cannot meet joint rate limits")
