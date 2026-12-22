"""An ordinary free box. All motion after reset comes from contact and forces."""
import mujoco
import numpy as np

from robotics.controller import Controller
from robotics.kinematics import Kinematics
from robotics.motion import straight
from simulation.environment import SCENE, Simulation, STALL_TORQUE

CLEARANCE = .158
GRASP_HEIGHT = .114
OPEN = .26
CLOSE = -.025
# Lateral clearance for the fixed finger during vertical approach.
JAW_OFFSET = np.array([.007, 0])


class BlockTrial:
    def __init__(self, source=(.20, .05), destination=(.21, -.05), torque=.16, speed=.055):
        self.sim = Simulation(SCENE.with_name("block.xml"))
        m = self.sim.model
        m.qpos0[6:8] = source
        if not 0 < torque <= STALL_TORQUE:
            raise ValueError("Invalid grip torque")
        self.torque = torque
        self.speed = speed
        self.destination = np.asarray(destination)
        self.kin = Kinematics(m)
        self.robot = Controller(self.sim, mujoco.MjModel.from_xml_path(str(SCENE)))
        block = m.geom("block").id
        self.support = frozenset((block, m.geom("table").id))

        self.fingers = {frozenset((block, i)) for i in range(m.ngeom)
                        if m.geom_contype[i] and m.geom_bodyid[i] in
                        (m.body("gripper").id, m.body("moving_jaw_so101_v1").id)}
        self.reset()

    def reset(self):
        self.sim.reset()
        self.sim.jaw_limit = .16
        self.robot.stop()
        self.robot.gripping = False
        self.robot.allowed = {self.support}
        self.phase = "ready"

    @property
    def block(self):
        return self.sim.data.qpos[6:9].copy()

    def advance(self, wait=.08):
        r = self.robot
        remaining = int(wait/r.dt)
        while r.busy or remaining:
            if not r.busy:
                remaining -= 1
            r.update()
            self.sim.step()
            if r.error:
                raise RuntimeError(r.error)
            yield

    def line(self, name, xy, height):
        self.phase = name
        r = self.robot
        r.start(straight(self.kin, self.sim.data.ctrl.copy(), np.r_[xy, height], r.dt, self.speed))
        yield from self.advance()

    def jaw(self, angle):
        self.robot.move(np.r_[self.sim.data.ctrl[:5], angle], speed=.6)
        yield from self.advance(.2)

    def verify_grip(self):
        m, d = self.sim.model, self.sim.data
        touched = {m.geom_bodyid[g] for c in d.contact if frozenset(c.geom) in self.fingers
                   for g in c.geom if g != m.geom("block").id}
        if len(touched) != 2:
            raise RuntimeError("Lost two-sided grip")

    def run(self):
        r = self.robot
        self.phase = "approach"
        source = self.block[:2] - JAW_OFFSET
        destination = self.destination - JAW_OFFSET
        q = self.kin.vertical(np.r_[source, CLEARANCE], r.positions[:5])
        r.move(np.r_[q, OPEN])
        yield from self.advance()
        yield from self.line("descend", source, GRASP_HEIGHT)
        r.allowed.update(self.fingers)
        self.phase = "close"
        self.sim.jaw_limit = self.torque
        r.gripping = True
        yield from self.jaw(CLOSE)
        self.verify_grip()
        yield from self.line("lift", source, CLEARANCE)
        self.verify_grip()
        if self.block[2] < .048:
            raise RuntimeError("Insufficient lift")
        yield from self.line("transfer", destination, CLEARANCE)
        self.verify_grip()
        yield from self.line("lower", destination, GRASP_HEIGHT)
        self.verify_grip()
        self.phase = "release"
        self.sim.jaw_limit = .16
        r.gripping = False
        yield from self.jaw(OPEN)
        r.allowed = {self.support}
        yield from self.line("retract", destination, CLEARANCE)
        yield from self.advance(.3)
        self.error_mm = 1000*np.linalg.norm(self.block - np.r_[self.destination, .013])
        if not any(frozenset(c.geom) == self.support for c in self.sim.data.contact):
            raise RuntimeError("Block is not resting on the table")
        velocity = self.sim.data.qvel[6:]
        if (self.error_mm > 3 or np.linalg.norm(velocity[:3]) > .002
                or np.linalg.norm(velocity[3:]) > .02):
            raise RuntimeError(f"Unsettled or misplaced block ({self.error_mm:.2f} mm)")
        self.phase = "verified"
