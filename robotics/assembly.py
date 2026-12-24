"""Supplied placement sequences for the SO-101, independent of autonomous planning."""
import xml.etree.ElementTree as ET
from collections import deque

import mujoco
import numpy as np

from robotics.controller import Controller, trajectory
from robotics.kinematics import Kinematics
from robotics.motion import straight
from robotics.routing import approach, clear
from robotics.grasp import GRIPS
from robotics.recovery import Fault, Issue, Recovery, check_supply
from simulation.brick import HEIGHT, PITCH, add_brick
from simulation.connections import Connections, add_welds
from simulation.editor import GRID, add_plate
from planning.structure import Brick, Target, cells, yaw_matrix, PLATE_HALF
from robotics.verification import Tolerance, confirm
from simulation.environment import SCENE, Simulation

DEST = np.array([.21, -.06])
SUPPLY = [(.20, .05), (.245, .05), (.155, .05), (.20, .105), (.245, .105)]
OFFSET = GRIPS["width"].offset
PICK = .1065
OPEN = GRIPS["width"].opening
TORQUE = .14
MAX_PRESS = 4.0  # N, simulation abort threshold, not a hardware rating
SEAT_BACKOFF_LOAD = 3.2  # N, leave headroom for unloading before the abort limit
GUARDED_CORRECTION = .0015  # Use guarded seating near the 2 mm visual correction limit.
SEQUENCES = {
    "single": ((0, 0, 0),),
    "stack": ((0, 0, 0), (0, 0, 1)),
    "tower": ((0, 0, 0), (0, 0, 1), (0, 0, 2)),
    "step": ((0, 0, 0), (0, 1, 1)),
    "bridge": ((0, -2, 0), (0, 2, 0), (0, 0, 1)),
    "rotated": ((0, 0, 0, 0),),
}


def scene(names, supply=SUPPLY, obstacles=(), cameras=()):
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
    for camera in cameras:
        ET.SubElement(world, "camera", camera)
    for centre, half_size in obstacles:
        ET.SubElement(world, "geom", type="box", pos=" ".join(map(str, centre)),
                      size=" ".join(map(str, half_size)), rgba=".6 .2 .1 1")
    add_plate(world, (*DEST, HEIGHT), GRID)
    for name, xy in zip(names, supply):
        add_brick(world, name, (*xy, .0001), np.pi/2)
    add_welds(root, ("plate", *names))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Assembly:
    def __init__(self, instructions=((0, 0, 0),), *, target=None, supply=SUPPLY,
                 tolerance=None, obstacles=(), cameras=(), visual_check=None, visual_pose=None,
                 visual_pickup=None, visual_support=None):
        if not 1 <= len(instructions) <= min(len(supply), 5):
            raise ValueError("One to five supply bricks required")
        self.grips = tuple(row[4] if len(row) == 5 else "width" for row in instructions)
        if any(g not in GRIPS for g in self.grips) or any(len(row) not in (3,4,5) for row in instructions):
            raise ValueError("Expected x, y, layer and optional yaw and grip")
        self.instructions = [(*row, 90) if len(row) == 3 else tuple(row[:4]) for row in instructions]
        for x, y, level, yaw in self.instructions:
            w, h = (2, 1) if yaw == 0 else (1, 2)
            if yaw not in (0, 90) or abs(x)+w > PLATE_HALF or abs(y)+h > PLATE_HALF or level not in range(5):
                raise ValueError("Use the central 8x8 studs, up to five layers")
        planned = Target(tuple(Brick(*row) for row in self.instructions))
        self.target = target or planned
        self.tolerance = tolerance or (Tolerance() if target is not None else Tolerance(.5, 1.5))
        self.names = tuple(f"part{i}" for i in range(len(instructions)))
        self.initial = (self.names, tuple(self.instructions), self.grips)
        self.sim = Simulation(scene(self.names, supply, obstacles, cameras))
        self.visual_check = visual_check
        self.visual_pose = visual_pose
        self.visual_pickup = visual_pickup
        self.visual_support = visual_support
        self.supply = tuple(supply)
        self.kin = Kinematics(self.sim.model)
        self.robot = Controller(self.sim, mujoco.MjModel.from_xml_path(str(SCENE)))
        self.reset()

    def reset(self):
        self.sim.reset()
        self.names, rows, self.grips = self.initial
        self.instructions = list(rows)
        m = self.sim.model
        self.sim.jaw_limit = TORQUE
        self.last_seat = None
        self.guarded_placement = False
        self.seat_force = deque(maxlen=9)
        self.release_gap = .09
        self.result = None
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

    def advance(self, wait=.05, *, guarded_seat=False):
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
            if self.phase in ("seat", "release", "seat unload"):
                load = sum(f for pair, f in self.links.pressure.items()
                           if self.active in pair and pair <= self.bench)
                if not np.isfinite(load):
                    raise Fault(Issue.INVALID, "Non-finite contact load")
                self.peak_press = max(load, self.peak_press)
                if guarded_seat:
                    self.seat_force.append(load)
                if load > MAX_PRESS:
                    raise Fault(Issue.OVERLOAD, f"Insertion limit exceeded ({load:.2f} N)")
                if guarded_seat and (load >= SEAT_BACKOFF_LOAD
                                     or self.links.connected(self.plate, self.active)):
                    jaw = self.sim.data.ctrl[5]
                    r.stop()
                    self.sim.data.ctrl[5] = jaw
                    yield
                    return
            yield

    def line(self, phase, xy, z, speed=.085, *, guarded_seat=False):
        self.phase = phase
        free = phase not in ("transfer", "align", "correct")
        ids = list(self.bench)
        self.allowed[self.active, ids] = self.allowed[ids, self.active] = free
        r = self.robot
        end_yaw = None
        if phase == "transfer" and self.grips[self.completed] == "length":
            end_yaw = GRIPS["length"].target_roll(self.instructions[self.completed][3])
        r.start(straight(self.kin, self.sim.data.ctrl.copy(), np.r_[xy, z], r.dt, speed,
                         end_yaw=end_yaw))
        if guarded_seat:
            yield from self.advance(guarded_seat=True)
        else:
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
        if self.phase in ("lift", "transfer", "rotate", "align", "correct", "reseat lift", "seat unload"):
            if self.has_grip():
                self.last_contact = d.time
            elif d.time-self.last_contact > .016:
                raise Fault(Issue.DROP, "Lost grip during motion")
        if self.phase == "survey":
            return
        # Allow small elastic motion during seating. Never continue on a broken base.
        for j in range(self.completed):
            part = d.body(self.names[j])
            x, y, layer, yaw = self.instructions[j]
            target = np.r_[DEST + np.array([x, y])*PITCH, (layer+1)*HEIGHT]
            rotation = part.xmat.reshape(3, 3) @ yaw_matrix(yaw).T
            if not self.links.connected(self.plate, part.id):
                raise Fault(Issue.DISTURBED, f"Previously placed brick {j+1} detached")
            if (np.linalg.norm(part.xpos-target) > .001
                    or rotation[2,2]+abs(rotation[0,0]+rotation[1,1]) < 1+2*np.cos(np.deg2rad(4))):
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
            trace = rot[2, 2] + abs(rot[1, 0]-rot[0, 1] if yaw else rot[0, 0]+rot[1, 1])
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
        centre = check_supply(self)
        if self.visual_pickup is None:
            part = self.sim.data.body(self.active)
            angle = np.arctan2(part.xmat[3], part.xmat[0])
        else:
            slot = self.initial[0].index(self.names[i])
            seen = self.visual_pickup(self, slot, np.r_[self.supply[slot], 0.], 90)
            centre, angle = seen[:2], np.deg2rad(seen[3])
            nominal = np.asarray(self.supply[slot])
            if np.linalg.norm(centre-nominal) <= .0002:
                centre = nominal  # Use the calibrated supply fixture within RGB uncertainty.
        roll = angle % np.pi - np.pi/2
        if abs(roll) < .01:
            roll = 0.
        grip = GRIPS[self.grips[i]]
        roll += grip.pickup_roll
        if roll > np.pi/2:
            roll -= np.pi
        source = centre - grip.offset*np.array([np.cos(roll), np.sin(roll)])
        side = grip.direction(grip.target_roll(yaw))
        destination = DEST + np.array([x, y])*PITCH - grip.offset*side
        q = self.kin.vertical(np.r_[source, .158], r.positions[:5], roll)
        r.start(approach(self, np.r_[q, grip.opening], source, roll))
        yield from self.advance()
        current = check_supply(self)
        if self.visual_pickup is not None:
            current = self.visual_pickup(self, slot, np.r_[centre, 0.], np.rad2deg(angle))[:2]
        if np.linalg.norm(current - centre) > .0005:
            raise Fault(Issue.GRASP, "Supply moved during approach")
        yield from self.line("descend", source, PICK)
        self.phase = "close"
        r.gripping = True
        yield from self.jaw(-.025)
        self.check_grip()
        lengthwise = self.grips[i] == "length"
        speed = .115 if lengthwise else .085
        if lengthwise:
            # The angled jaw can squeeze the brick out during a long carry.
            self.sim.jaw_limit = min(self.sim.jaw_limit, .09)
        yield from self.line("lift", source, .158, speed)
        self.check_grip()
        if self.visual_pickup is not None:
            seen = self.visual_pickup(self, slot, np.r_[centre, .158-PICK], np.rad2deg(angle))
            if seen[2] < .04:
                raise Fault(Issue.DROP, "Camera did not see the brick lift")
        yield from self.line("transfer", destination, .158, speed)
        self.check_grip()
        turn = grip.target_roll(yaw) - roll if self.grips[i] == "width" else 0.
        if abs(turn) > 1e-6:
            self.phase = "rotate"
            goal = self.sim.data.ctrl.copy()
            goal[4] += turn
            r.move(goal)
            yield from self.advance()
            self.check_grip()
        target = DEST + np.array([x, y])*PITCH
        height = (layer+1)*HEIGHT
        # Use measured support drift for upper layers, not a nominal grid alone.
        supports = [(self.sim.data.body(self.names[j]).xpos if self.visual_support is None else
                     self.visual_support(Brick(sx, sy, sl, orientation))) -
                    np.r_[DEST + np.array([sx, sy])*PITCH, (sl+1)*HEIGHT]
                    for j, (sx, sy, sl, orientation) in enumerate(self.instructions[:i])
                    if sl == layer-1 and cells(x, y, yaw//90) & cells(sx, sy, orientation//90)]
        if supports:
            drift = np.mean(supports, axis=0)
            target += drift[:2]
            height += drift[2]
        clearance = .008 if lengthwise else .005
        if lengthwise and self.guarded_placement:
            # Keep the carried brick above adjacent studs during lateral correction.
            clearance += .006
        hover = PICK+height+clearance
        yield from self.line("align", destination, hover, speed)
        self.check_grip()
        part = self.sim.data.body(self.names[i])
        target += self.support_shift(i)
        # Correct the actual slip, then infer the descent from the brick bottom.
        predicted = np.r_[target, hover - PICK]
        if self.visual_pose is None:
            measured = part.xpos
        else:
            try:
                measured = self.visual_pose(self, i, predicted, yaw)
                if np.linalg.norm(target-measured[:2]) > .002:
                    raise Fault(Issue.ALIGN, "Initial observation outside the visual correction envelope")
            except Fault as fault:
                if fault.issue not in (Issue.VISION, Issue.ALIGN):
                    raise
                self.recovery.retry(self, Fault(Issue.ALIGN, str(fault)),
                                    "raise the held brick and take a second observation")
                hover += .004
                yield from self.line("align", destination, hover, .012)
                self.check_grip()
                predicted[2] += .004
                measured = self.visual_pose(self, i, predicted, yaw)
        correction = target - measured[:2]
        if self.visual_pose is not None and np.linalg.norm(correction) > .002:
            raise Fault(Issue.ALIGN, "Visual correction exceeds 2 mm envelope")
        if self.visual_pose is not None and np.linalg.norm(correction) > GUARDED_CORRECTION:
            self.guarded_placement = True
        destination = destination + correction
        yield from self.line("correct", destination, hover, .012)
        self.check_grip()
        while True:
            measured = (part.xpos if self.visual_pose is None else
                        self.visual_pose(self, i, measured + np.r_[correction, 0], yaw))
            error = target - measured[:2]
            if np.linalg.norm(error) <= .00025:
                break
            if np.linalg.norm(error) > .002:
                raise Fault(Issue.ALIGN, "Correction exceeds 2 mm envelope")
            self.recovery.retry(self, Fault(Issue.ALIGN, "Residual error above 0.25 mm"),
                                "measure and realign at reduced speed")
            destination += error
            yield from self.line("correct", destination, hover, .006)
            self.check_grip()
            correction = error
        depth = hover + height - measured[2]
        if abs(depth - PICK - height) > .004:
            raise Fault(Issue.DROP, "Excessive vertical slip")
        # First brick-on-brick interface. Compensate jaw-induced roll during
        # compression. Do not accumulate this bias up the tower or on bridges.
        parallel = any(sl == layer-1 and angle == yaw and
                       cells(x, y, yaw//90) & cells(sx, sy, angle//90)
                       for sx, sy, sl, angle in self.instructions[:i])
        self.release_gap = .06 if supports and not parallel and self.grips[i] == "width" else grip.release
        bias = .0002*side if layer == 1 and len(supports) == 1 and parallel else 0.
        if lengthwise:
            # The end grip slips down further as the wrist descends.
            depth += .0006
            bias = .00015*side if yaw else 0.
        if self.visual_pose is not None:
            # Leave clearance for depth uncertainty. Contact and the existing
            # connection check still decide whether the brick seated.
            depth += .0003
        if self.guarded_placement:
            destination, depth = yield from self.contact_seat(
                destination, depth, hover, bias, target, height, yaw, measured, lengthwise)
        else:
            yield from self.line("seat", destination+bias, depth-.0004, .004 if lengthwise else .01)
        if lengthwise:
            self.sim.jaw_limit = TORQUE
        self.phase = "release"
        r.gripping = False
        # A full opening here hits neighbouring studs. Clear the fixed jaw first.
        yield from self.jaw(self.release_gap)
        while not self.links.connected(self.plate, self.active):
            yield from self.retry_seat(part, target, height, destination, depth)
        destination = destination - .001*side
        yield from self.line("clear", destination, depth-.0004, .012)
        yield from self.line("retract", destination, .158)
        self.last_seat = (target, height, destination, depth, side)
        if self.visual_check is not None:
            yield from self.visual_check(self, i+1)
        self.verify(i+1)

    def contact_seat(self, destination, depth, hover, bias, target, height, yaw, measured, lengthwise):
        """Use the contact normal for lateral jams and reobserve uncertain depth."""
        xy = destination.copy()
        fault = Fault(Issue.CONNECTION, "Guarded press did not engage the studs")
        for attempt in range(3):
            if attempt:
                yield from self.line("correct", xy, hover, .006)
                self.check_grip()
            self.seat_force.clear()
            yield from self.line("seat", xy+bias, depth-.0004, .004 if lengthwise else .006,
                                 guarded_seat=True)
            actual = self.kin.forward(self.sim.data.ctrl[:5], np.eye(4))[:3, 3]
            if self.links.connected(self.plate, self.active):
                return xy, actual[2]+.0004
            reaction = self.seating_normal()
            magnitude = np.linalg.norm(reaction)
            rise = self.seat_force[-1]-self.seat_force[0] if self.seat_force else 0.
            early_mm = (actual[2]-(depth-.0004))*1000
            if magnitude >= .05:
                action = "unload vertically before a small lateral correction"
            else:
                action = "unload and reobserve the held brick before changing alignment"
            self.recovery.retry(self, fault,
                                f"{action} ({early_mm:.2f} mm remaining, {rise:+.2f} N over last samples)")
            yield from self.line("seat unload", actual[:2], hover, .004)
            self.check_grip()
            if magnitude >= .05:
                xy += .0004 * reaction/magnitude
            else:
                estimate = self.visual_pose(self, self.completed, measured, yaw)
                correction = target-estimate[:2]
                new_depth = hover+height-estimate[2]+.0003+(.0006 if lengthwise else 0.)
                if (np.linalg.norm(correction) > .0008 or abs(new_depth-depth) > .0008
                        or (np.linalg.norm(correction) < .0001 and abs(new_depth-depth) < .0001)):
                    raise Fault(Issue.CONNECTION, "Fresh camera estimate did not justify a bounded retry")
                xy = actual[:2]-bias+correction
                depth = new_depth
                measured = estimate + np.r_[correction, 0.]
        raise fault

    def seating_normal(self):
        """Lateral component of support normal force acting on the held brick."""
        data, model = self.sim.data, self.sim.model
        normal = np.zeros(2)
        force = np.empty(6)
        for index, contact in enumerate(data.contact):
            a, b = model.geom_bodyid[contact.geom]
            if self.active not in (a, b) or not {a, b} <= self.bench:
                continue
            mujoco.mj_contactForce(model, data, index, force)
            sign = 1 if b == self.active else -1
            normal += sign*force[0]*contact.frame[:2]
        return normal

    def retry_seat(self, part, target, height, destination, depth, *, counted=False):
        fault = Fault(Issue.CONNECTION, "Released without a stable connection")
        if (np.linalg.norm(part.xpos[:2]-target) > .00025
                or abs(part.xpos[2]-height) > .0003 or part.xmat[8] < .9998
                or np.linalg.norm(part.cvel) > .02):
            raise Fault(Issue.CONNECTION, "Loose placement outside safe re-press envelope")
        if not counted:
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
        yield from self.jaw(self.release_gap)

    def recover_pick(self, fault):
        r = self.robot
        r.stop()
        r.gripping = False
        if self.grips[self.completed] == "length":
            self.sim.jaw_limit = TORQUE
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
        r.move(np.r_[self.sim.data.ctrl[:5], GRIPS[self.grips[self.completed]].opening], speed=.25)
        yield from self.advance(.85)
        check_supply(self)
        yield from self.retreat()

    def retreat(self):
        """Check an upward escape against the measured scene before moving."""
        xy = self.sim.data.ctrl.copy()
        origin = self.kin.forward(xy[:5], np.eye(4))[:3, 3]
        if origin[2] < .157:
            path = straight(self.kin, xy, np.r_[origin[:2], .158], self.robot.dt, .045)
            if not clear(self, path):
                raise Fault(Issue.COLLISION, "Upward retreat obstructed")
            self.phase = "retreat"
            self.robot.start(path)
            yield from self.advance()
        if self.completed:
            self.verify(self.completed)

    def park_for_view(self):
        """Try a screened empty-hand move away from the plate cameras."""
        if self.robot.gripping:
            return False
        start = self.sim.data.ctrl.copy()
        goal = np.r_[np.zeros(5), start[5]]
        path = trajectory(start, goal, self.robot.dt)
        if not clear(self, path):
            return False
        phase = self.phase
        self.phase = "camera clearance"
        self.robot.start(path)
        yield from self.advance()
        self.phase = phase
        return True

    def return_home(self):
        """Return the empty arm to the reset pose after a verified build."""
        start = self.sim.data.ctrl.copy()
        goal = np.zeros(6)
        wrist = self.kin.forward(start[:5], np.eye(4))
        yaw = np.arctan2(wrist[1, 0], wrist[0, 0])
        self.phase = "return home"
        self.robot.start(approach(self, goal, wrist[:2, 3], yaw))
        yield from self.advance()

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

    def fallen(self):
        return [i for i in range(self.completed)
                if not self.links.connected(self.plate, self.sim.model.body(self.names[i]).id)]

    def rebuild(self, fault):
        """Preserve verified survivors and reconstruct the missing subsequence."""
        if self.robot.gripping or self.phase not in ("approach", "descend", "stability", "retract"):
            raise fault
        if (self.phase == "stability" and self.last_seat is not None
                and self.fallen() == [self.completed-1]):
            target, height, cleared, depth, side = self.last_seat
            part = self.sim.data.body(self.names[-1])
            if (np.linalg.norm(part.xpos[:2]-target) <= .00025
                    and abs(part.xpos[2]-height) <= .0003 and part.xmat[8] >= .9998
                    and np.linalg.norm(part.cvel) <= .02):
                # A loose top brick can remain seated on the studs. Reverse the
                # just-completed withdrawal instead of treating it as table stock.
                self.completed -= 1
                self.recovery.retry(self, fault, "return to a detached but seated top brick")
                destination = cleared + .001*side
                yield from self.line("return", cleared, depth-.0004, .04)
                yield from self.line("seat", destination, depth-.0004, .01)
                if not self.links.connected(self.plate, self.active):
                    yield from self.retry_seat(part, target, height, destination, depth, counted=True)
                yield from self.line("clear", cleared, depth-.0004, .012)
                yield from self.line("retract", cleared, .158)
                self.verify(len(self.names))
                return
        self.robot.stop()
        self.recovery.retry(self, fault, "survey collapse and rebuild detached placements")
        self.phase = "survey"
        yield from self.advance(.6)
        missing = self.fallen()
        kept = [j for j in range(self.completed) if j not in missing]
        if not missing:
            raise fault
        # Keep the original dependency order among both survivors and repairs.
        for j in kept:
            x, y, z, yaw = self.instructions[j]
            if any(l+1 == z and cells(x, y, yaw//90) & cells(a, b, r//90)
                   for a, b, l, r in (self.instructions[k] for k in missing)):
                raise Fault(Issue.DISTURBED, "Survivor obstructs a missing support")
        order = kept + missing + list(range(self.completed, len(self.names)))
        self.names = tuple(self.names[k] for k in order)
        self.grips = tuple(self.grips[k] for k in order)
        self.instructions = [self.instructions[k] for k in order]
        self.completed = len(kept)
        if kept:
            self.verify(len(kept))
        for name in self.names[len(kept):len(kept)+len(missing)]:
            self.active = self.sim.model.body(name).id
            check_supply(self)
        yield from self.retreat()

    def run(self):
        if self.recovery.terminal:
            raise RuntimeError("Reset required after a terminal failure")
        try:
            self.deadline = self.sim.data.time + 60.
            while True:
                try:
                    if self.completed == len(self.instructions):
                        yield from confirm(self)
                        if self.visual_check is not None:
                            yield from self.visual_check(self, self.completed)
                        break
                    yield from self.place(self.completed)
                    self.deadline = self.sim.data.time + 60.
                except Fault as fault:
                    if fault.issue in (Issue.GRASP, Issue.DROP):
                        yield from self.recover_pick(fault)
                    elif fault.issue == Issue.DISTURBED and self.fallen():
                        yield from self.rebuild(fault)
                    elif fault.issue in (Issue.COLLISION, Issue.DISTURBED):
                        yield from self.recover_empty(fault)
                    else:
                        raise
            yield from self.return_home()
            self.phase = "verified"
        except (RuntimeError, ValueError) as exc:
            fault = exc if isinstance(exc, Fault) else Fault(Issue.MOTION, str(exc))
            self.recovery.halt(self, fault)
            if exc is fault:
                raise
            raise fault from exc
