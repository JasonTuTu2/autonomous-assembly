"""Supplied placement sequences for the SO-101, independent of autonomous planning."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robotics.controller import Controller
from robotics.kinematics import Kinematics
from robotics.motion import straight
from robotics.recovery import Fault, Issue, Recovery, check_supply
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
        self.recovery = Recovery()
        self.deadline = np.inf
        self.last_contact = 0.
        self.next_monitor = 0.
        self.active = None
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
            self.check_state()
            r.update(contact_check=self.unexpected)
            if r.error:
                kind = Issue.TIMEOUT if "timeout" in r.error else Issue.COLLISION
                raise Fault(kind, r.error)
            before = self.sim.data.time
            self.sim.step()
            if self.sim.data.time <= before:
                raise Fault(Issue.INVALID, "Clock stalled or reset")
            self.links.update(self.sim.data)
            if self.phase in ("seat", "release"):
                load = sum(f for pair, f in self.links.pressure.items()
                           if self.active in pair and pair <= self.bench)
                if not np.isfinite(load):
                    raise Fault(Issue.INVALID, "Non-finite contact load")
                self.peak_press = max(load, self.peak_press)
                if load > MAX_PRESS:
                    raise Fault(Issue.OVERLOAD, f"Insertion limit exceeded ({load:.2f} N)")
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

    def has_grip(self):
        touched = set()
        for bodies, pair in self.contacts():
            if self.active in bodies:
                touched.update(self.fingers & bodies)
        return touched == self.fingers

    def check_grip(self):
        if not self.has_grip():
            issue = Issue.GRASP if self.phase == "close" else Issue.DROP
            raise Fault(issue, "Lost grip on one or both fingers")
        self.last_contact = self.sim.data.time

    def check_state(self):
        d = self.sim.data
        if (not np.isfinite(d.time) or not np.isfinite(d.qpos).all()
                or not np.isfinite(d.qvel).all() or not np.isfinite(d.ctrl).all()):
            raise Fault(Issue.INVALID, "Non-finite clock or pose")
        if d.time > self.deadline:
            raise Fault(Issue.TIMEOUT, "Placement exceeded 60 simulated seconds")
        if d.time < self.next_monitor:
            return
        self.next_monitor = d.time + .004
        if self.phase in ("lift", "transfer", "rotate", "align", "correct", "reseat lift"):
            if self.has_grip():
                self.last_contact = d.time
            elif d.time-self.last_contact > .016:
                raise Fault(Issue.DROP, "Lost grip during motion")
        # Allow small elastic motion during seating. Never continue on a broken base.
        for j in range(self.completed):
            part = d.body(self.names[j])
            x, y, layer, yaw = self.instructions[j]
            target = np.r_[DEST + np.array([x, y])*PITCH, (layer+1)*HEIGHT]
            rotation = part.xmat.reshape(3, 3) @ yaw_matrix(yaw).T
            if not self.links.connected(self.plate, part.id):
                raise Fault(Issue.DISTURBED, f"Previously placed brick {j+1} detached")
            if (np.linalg.norm(part.xpos-target) > .001
                    or np.trace(rotation) < 1+2*np.cos(np.deg2rad(4))):
                if self.phase == "settle" and np.linalg.norm(part.xpos-target) < .002:
                    continue
                raise Fault(Issue.DISTURBED, f"Previously placed brick {j+1} moved or detached")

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
                raise Fault(Issue.CONNECTION if i == count-1 else Issue.DISTURBED,
                            f"Brick {i+1} failed to connect")
            if not (error <= .5 and angle <= 1.5 and np.linalg.norm(part.cvel) <= .02):
                raise Fault(Issue.DISTURBED, f"Brick {i+1} displaced ({error:.2f} mm, {angle:.2f} deg)")
            errors.append(error)
            angles.append(angle)
        self.error_mm = max(errors)
        self.angle_deg = max(angles)
        self.completed = count

    def place(self, i):
        r = self.robot
        x, y, layer, yaw = self.instructions[i]
        self.active = self.sim.model.body(self.names[i]).id
        for finger in self.fingers:
            self.allowed[finger, :] = self.allowed[:, finger] = False
            self.allowed[finger, self.active] = self.allowed[self.active, finger] = True
        self.phase = "approach"
        source = check_supply(self) - [OFFSET, 0]
        side = np.array([1., 0.]) if yaw else np.array([0., -1.])
        destination = DEST + np.array([x, y])*PITCH - OFFSET*side
        q = self.kin.vertical(np.r_[source, .158], r.positions[:5])
        r.move(np.r_[q, OPEN])
        yield from self.advance()
        current = check_supply(self) - [OFFSET, 0]
        if np.linalg.norm(current - source) > .0005:
            raise Fault(Issue.GRASP, "Supply moved during approach")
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
        while np.linalg.norm(part.xpos[:2]-target) > .00025:
            error = target - part.xpos[:2]
            if np.linalg.norm(error) > .002:
                raise Fault(Issue.ALIGN, "Correction exceeds 2 mm envelope")
            self.recovery.retry(self, Fault(Issue.ALIGN, "Residual error above 0.25 mm"),
                                "measure and realign at reduced speed")
            destination += error
            yield from self.line("correct", destination, PICK+height+.005, .006)
            self.check_grip()
        depth = PICK+height+.005 + height - part.xpos[2]
        if abs(depth - PICK - height) > .004:
            raise Fault(Issue.DROP, "Excessive vertical slip")
        yield from self.line("seat", destination, depth-.0004, .01)
        self.phase = "release"
        r.gripping = False
        # A full opening here hits neighbouring studs. Clear the fixed jaw first.
        yield from self.jaw(.09)
        while not self.links.connected(self.plate, self.active):
            yield from self.retry_seat(part, target, height, destination, depth)
        destination = destination - .001*side
        yield from self.line("clear", destination, depth-.0004, .012)
        yield from self.line("retract", destination, .158)
        self.verify(i+1)

    def retry_seat(self, part, target, height, destination, depth):
        fault = Fault(Issue.CONNECTION, "Released without a stable connection")
        if (np.linalg.norm(part.xpos[:2]-target) > .00025
                or abs(part.xpos[2]-height) > .0003 or part.xmat[8] < .9998
                or np.linalg.norm(part.cvel) > .02):
            raise Fault(Issue.CONNECTION, "Loose placement outside safe re-press envelope")
        self.recovery.retry(self, fault, "regrip and repeat a bounded press")
        self.robot.gripping = True
        self.phase = "seat"
        yield from self.jaw(-.025)
        if not self.links.connected(self.plate, self.active):
            self.check_grip()
            yield from self.line("reseat lift", destination, depth+.002, .006)
            self.check_grip()
            if np.linalg.norm(part.xpos[:2]-target) > .00025:
                raise Fault(Issue.ALIGN, "Brick shifted while reseating")
            yield from self.line("seat", destination, depth-.0004, .004)
        self.phase = "release"
        self.robot.gripping = False
        yield from self.jaw(.09)

    def recover_pick(self, fault):
        r = self.robot
        r.stop()
        r.gripping = False
        # A loose brick can settle on the table, but never allow it to hit
        # the destination plate or an existing assembly during recovery.
        self.allowed[self.active, 0] = self.allowed[0, self.active] = True
        for body in self.bench - {0, self.active}:
            self.allowed[self.active, body] = self.allowed[body, self.active] = False
        wrist = self.sim.data.body("gripper")
        if wrist.xpos[1] < .02 or wrist.xmat[8] < .99999:
            raise Fault(Issue.DROP, "Cannot safely open over the build or with tilted jaws")
        self.recovery.retry(self, fault, "hold, inspect the supply area and re-pick")
        self.phase = "inspect"
        yield from self.advance(.25)
        r.move(np.r_[self.sim.data.ctrl[:5], OPEN], speed=.25)
        yield from self.advance(.85)
        check_supply(self)
        yield from self.retreat()

    def retreat(self):
        """Check an upward escape against the measured scene before moving."""
        xy = self.sim.data.ctrl.copy()
        origin = self.kin.forward(xy[:5], np.eye(4))[:3, 3]
        if origin[2] < .157:
            path = straight(self.kin, xy, np.r_[origin[:2], .158], self.robot.dt, .045)
            m = self.sim.model
            probe = mujoco.MjData(m)
            probe.qpos[:] = self.sim.data.qpos
            for q in [*path[::10], path[-1]]:
                probe.qpos[:6] = q
                mujoco.mj_fwdPosition(m, probe)
                if any(a not in self.bench or b not in self.bench
                       for a, b in m.geom_bodyid[probe.contact.geom]):
                    raise Fault(Issue.COLLISION, "Upward retreat obstructed")
            self.phase = "retreat"
            self.robot.start(path)
            yield from self.advance()
        if self.completed:
            self.verify(self.completed)

    def recover_empty(self, fault):
        # Never reverse through an unknown obstacle or pull a connected brick.
        if self.phase != "descend" or self.robot.gripping:
            raise fault
        self.robot.stop()
        if fault.issue == Issue.COLLISION:
            probe = mujoco.MjData(self.sim.model)
            probe.qpos[:] = self.sim.data.qpos
            mujoco.mj_fwdPosition(self.sim.model, probe)
            if any(a not in self.bench or b not in self.bench
                   for a, b in self.sim.model.geom_bodyid[probe.contact.geom]):
                raise fault
        elif any(not self.links.connected(self.plate, self.sim.model.body(name).id)
                 for name in self.names[:self.completed]):
            raise fault
        self.recovery.retry(self, fault, "settle, verify supports and replan pickup")
        self.phase = "settle"
        # Refresh stale contacts at the post-step pose before the next control tick.
        mujoco.mj_forward(self.sim.model, self.sim.data)
        yield from self.advance(.25)
        check_supply(self)
        if self.completed:
            self.verify(self.completed)
        yield from self.retreat()

    def run(self):
        if self.recovery.terminal:
            raise RuntimeError("Reset required after a terminal failure")
        try:
            for i in range(len(self.instructions)):
                self.deadline = self.sim.data.time + 60.
                while True:
                    try:
                        yield from self.place(i)
                        break
                    except Fault as fault:
                        if fault.issue in (Issue.GRASP, Issue.DROP):
                            yield from self.recover_pick(fault)
                        elif fault.issue in (Issue.COLLISION, Issue.DISTURBED):
                            yield from self.recover_empty(fault)
                        else:
                            raise
            self.phase = "verified"
        except (RuntimeError, ValueError) as exc:
            fault = exc if isinstance(exc, Fault) else Fault(Issue.MOTION, str(exc))
            self.recovery.halt(self, fault)
            if exc is fault:
                raise
            raise fault from exc
