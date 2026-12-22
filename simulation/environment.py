from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parents[1] / "assets/robots/so101/workbench.xml"
# STS3215, 1:345 at 6 V. Peak values, not continuous ratings.
STALL_TORQUE = 16.5 * 0.0980665  # kgf cm to N m
FREE_SPEED = np.deg2rad(60) / 0.238  # radians per second


class Simulation:
    def __init__(self, scene=SCENE):
        self.model = (scene if isinstance(scene, mujoco.MjModel) else
                      mujoco.MjModel.from_xml_path(str(scene)))
        self.data = mujoco.MjData(self.model)
        self.model.actuator_ctrlrange[:] = self.model.jnt_range[self.model.actuator_trnid[:, 0]]
        self.jaw_limit = STALL_TORQUE
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.model.actuator_forcerange[:] = (-STALL_TORQUE, STALL_TORQUE)
        mujoco.mj_forward(self.model, self.data)
        self.paused = True

    def step(self):
        if self.paused:
            return
        # Direct-drive hinge transmissions in this MJCF. Reduce available
        # driving torque with speed, while retaining braking in reverse.
        # Use current joint velocities, since actuator_velocity lags integration.
        fraction = self.data.qvel[self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]] / FREE_SPEED
        limits = self.model.actuator_forcerange
        limits[:, 0] = -STALL_TORQUE * np.clip(1 + fraction, 0, 1)
        limits[:, 1] = STALL_TORQUE * np.clip(1 - fraction, 0, 1)
        limits[5] = np.clip(limits[5], -self.jaw_limit, self.jaw_limit)
        mujoco.mj_step(self.model, self.data)
