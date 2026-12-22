"""Supplied placement sequences for the SO-101, independent of autonomous planning."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robotics.controller import Controller
from robotics.kinematics import Kinematics
from robotics.motion import straight
from simulation.brick import HEIGHT, PITCH, add_brick
from simulation.connections import Connections, add_welds
from simulation.editor import add_plate
from planning.structure import cells, yaw_matrix
from simulation.environment import SCENE, Simulation

DEST = np.array([.21, -.06])
GRID = np.array([(i+.5, j+.5) for i in range(-4,4) for j in range(-4,4)])*PITCH
SUPPLY = [(.20, .05), (.245, .05), (.155, .05)]
OFFSET = .0035
PICK = .1065
OPEN = .22
TORQUE = .14
MAX_PRESS = 4.0  # N, simulation abort threshold, not a hardware rating
SEQUENCES = {
    "single": ((0, 0, 0),),
    "stack": ((0, 0, 0), (0, 0, 1)),
    "tower": ((0, 0, 0), (0, 0, 1), (0, 0, 2)),
    "step": ((0, 0, 0), (0, 1, 1)),
    "bridge": ((0, -2, 0), (0, 2, 0), (0, 0, 1)),
    "rotated": ((0, 0, 0, 0),),
}


def scene(names):
    root = ET.parse(SCENE).getroot()
    include = root.find("include")
    robot = ET.parse(SCENE.parent/include.get("file")).getroot()
    robot.find("compiler").set("meshdir", str(SCENE.parent / "assets"))
    root.remove(include)
    for child in reversed(list(robot)):
        if child.tag != "equality":
            root.insert(0, child)
    root.find("option").attrib.update(timestep=".0005", cone="elliptic", impratio="5")
    world = root.findall("worldbody")[-1]
    add_plate(world, (*DEST, HEIGHT), GRID)
    for name, xy in zip(names, SUPPLY):
        add_brick(world, name, (*xy, .0001), np.pi/2)
    add_welds(root, ("plate", *names))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Assembly:
    def __init__(self, instructions=((0, 0, 0),)):
        if not 1 <= len(instructions) <= len(SUPPLY):
            raise ValueError("One to three supply bricks required")
        self.instructions = [(*row, 90) if len(row) == 3 else tuple(row) for row in instructions]
        for x, y, level, yaw in self.instructions:
            w, h = (2, 1) if yaw == 0 else (1, 2)
            if yaw not in (0, 90) or abs(x)+w > 4 or abs(y)+h > 4 or level not in range(3):
                raise ValueError("Use the central 8x8 studs, up to three layers")
        self.names = tuple(f"part{i}" for i in range(len(instructions)))
        self.sim = Simulation(scene(self.names))
        self.kin = Kinematics(self.sim.model)
        self.robot = Controller(self.sim, mujoco.MjModel.from_xml_path(str(SCENE)))
        self.reset()

    def reset(self):
        self.sim.reset()
        m = self.sim.model
        self.sim.jaw_limit = TORQUE
        self.phase = "ready"
        self.completed = 0
        self.peak_press = self.error_mm = self.angle_deg = 0.
        self.plate = m.body("plate").id
        self.links = Connections(m, ("plate", *self.names), plates={self.plate: GRID})
        self.robot.stop()
        self.robot.gripping = False
        self.fingers = {m.body("gripper").id, m.body("moving_jaw_so101_v1").id}
        self.parts = {m.body(n).id for n in self.names}
        self.bench = self.parts | {0, self.plate}
        self.allowed = np.zeros((m.nbody, m.nbody), dtype=bool)
        self.allowed[np.ix_(list(self.bench), list(self.bench))] = True

    def unexpected(self):
        bodies = self.sim.model.geom_bodyid[self.sim.data.contact.geom]
        return not self.allowed[bodies[:, 0], bodies[:, 1]].all()

    def contacts(self):
        for c in self.sim.data.contact:
            yield set(self.sim.model.geom_bodyid[c.geom]), frozenset(c.geom)

    def advance(self, wait=.05):
        r = self.robot
        n = int(wait/r.dt)
        while r.busy or n:
            if not r.busy:
                n -= 1
            r.update(contact_check=self.unexpected)
            if r.error:
                raise RuntimeError(r.error)
            self.sim.step()
            self.links.update(self.sim.data)
            if self.phase in ("seat", "release"):
                load = sum(f for pair, f in self.links.pressure.items()
                           if self.active in pair and pair <= self.bench)
                self.peak_press = max(load, self.peak_press)
                if load > MAX_PRESS:
                    raise RuntimeError(f"Insertion limit exceeded ({load:.2f} N)")
            yield

    def line(self, phase, xy, z, speed=.085):
        self.phase = phase
        free = phase not in ("transfer", "align", "correct")
        ids = list(self.bench)
        self.allowed[self.active, ids] = self.allowed[ids, self.active] = free
        r = self.robot
        r.start(straight(self.kin, self.sim.data.ctrl.copy(), np.r_[xy, z], r.dt, speed))
        yield from self.advance()

    def jaw(self, target):
        self.robot.move(np.r_[self.sim.data.ctrl[:5], target], speed=.6)
        yield from self.advance(.85)

    def check_grip(self):
        touched = set()
        for bodies, pair in self.contacts():
            if self.active in bodies:
                touched.update(self.fingers & bodies)
        if touched != self.fingers:
            raise RuntimeError("Lost grip")

    def support_shift(self, index):
        """Lateral shift of the mating surface due to measured support rotation."""
        x, y, layer, yaw = self.instructions[index]
        shifts = []
        for j, (sx, sy, sl, angle) in enumerate(self.instructions[:index]):
            if sl != layer-1 or not cells(x, y, yaw//90) & cells(sx, sy, angle//90):
                continue
            actual = self.sim.data.body(self.names[j]).xmat.reshape(3, 3)
            offset = np.array([(x-sx)*PITCH, (y-sy)*PITCH, HEIGHT])
            shifts.append((actual @ yaw_matrix(angle).T @ offset - offset)[:2])
        if not shifts:
            return np.zeros(2)
        shift = np.mean(shifts, axis=0)
        # Ignore movement below the 0.1 mm IK accuracy threshold.
        return shift if np.linalg.norm(shift) > .0001 else np.zeros(2)

    def verify(self, count):
        errors, angles = [], []
        for i, (x, y, level, yaw) in enumerate(self.instructions[:count]):
            part = self.sim.data.body(self.names[i])
            target = np.r_[DEST + np.array([x, y])*PITCH, (level+1)*HEIGHT]
            error = np.linalg.norm(target - part.xpos)*1000
            rot = part.xmat.reshape(3, 3)
            trace = rot[1, 0]-rot[0, 1]+rot[2, 2] if yaw else np.trace(rot)
            angle = np.rad2deg(np.arccos(np.clip((trace-1)/2, -1, 1)))
            if not self.links.connected(self.plate, part.id):
                raise RuntimeError(f"Brick {i+1} failed to connect")
            if error > .5 or angle > 1.5 or np.linalg.norm(part.cvel) > .02:
                raise RuntimeError(f"Brick {i+1} displaced ({error:.2f} mm, {angle:.2f} deg)")
            errors.append(error)
            angles.append(angle)
        self.error_mm = max(errors)
        self.angle_deg = max(angles)
        self.completed = count

    def run(self):
        r = self.robot
        for i, (x, y, layer, yaw) in enumerate(self.instructions):
            self.active = self.sim.model.body(self.names[i]).id
            for finger in self.fingers:
                self.allowed[finger, :] = self.allowed[:, finger] = False
                self.allowed[finger, self.active] = self.allowed[self.active, finger] = True
            self.phase = "approach"
            source = self.sim.data.body(self.names[i]).xpos[:2] - [OFFSET, 0]
            side = np.array([1., 0.]) if yaw else np.array([0., -1.])
            destination = DEST + np.array([x, y])*PITCH - OFFSET*side
            q = self.kin.vertical(np.r_[source, .158], r.positions[:5])
            r.move(np.r_[q, OPEN])
            yield from self.advance()
            yield from self.line("descend", source, PICK)
            self.phase = "close"
            r.gripping = True
            yield from self.jaw(-.025)
            self.check_grip()
            yield from self.line("lift", source, .158)
            self.check_grip()
            yield from self.line("transfer", destination, .158)
            self.check_grip()
            if yaw == 0:
                self.phase = "rotate"
                goal = self.sim.data.ctrl.copy()
                goal[4] -= np.pi/2
                r.move(goal)
                yield from self.advance()
                self.check_grip()
            target = DEST + np.array([x, y])*PITCH
            height = (layer+1)*HEIGHT
            # Use measured support drift for upper layers, not a nominal grid alone.
            supports = [self.sim.data.body(self.names[j]).xpos -
                        np.r_[DEST + np.array([sx, sy])*PITCH, (sl+1)*HEIGHT]
                        for j, (sx, sy, sl, orientation) in enumerate(self.instructions[:i])
                        if sl == layer-1 and cells(x, y, yaw//90) & cells(sx, sy, orientation//90)]
            if supports:
                drift = np.mean(supports, axis=0)
                target += drift[:2]
                height += drift[2]
            yield from self.line("align", destination, PICK+height+.005)
            self.check_grip()
            part = self.sim.data.body(self.names[i])
            target += self.support_shift(i)
            # Correct the actual slip, then infer the descent from the brick bottom.
            destination = destination + target - part.xpos[:2]
            yield from self.line("correct", destination, PICK+height+.005, .012)
            self.check_grip()
            if np.linalg.norm(part.xpos[:2]-target) > .00025:
                raise RuntimeError("Alignment error before insertion")
            depth = PICK+height+.005 + height - part.xpos[2]
            if abs(depth - PICK - height) > .004:
                raise RuntimeError("Excessive vertical slip")
            yield from self.line("seat", destination, depth-.0004, .01)
            self.phase = "release"
            r.gripping = False
            # A full opening here hits neighbouring studs. Clear the fixed jaw first.
            yield from self.jaw(.09)
            destination = destination - .001*side
            yield from self.line("clear", destination, depth-.0004, .012)
            yield from self.line("retract", destination, .158)
            self.verify(i+1)
        self.phase = "verified"
