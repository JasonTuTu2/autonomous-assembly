"""Supplied placement sequences for the SO-101, independent of autonomous planning."""
import xml.etree.ElementTree as ET
from collections import deque
from copy import copy
from itertools import permutations

import mujoco
import numpy as np

from robotics.controller import Controller, trajectory
from robotics.kinematics import Kinematics
from robotics.motion import straight
from robotics.routing import approach, clear
from robotics.grasp import GRIPS
from robotics.recovery import Fault, Issue, Recovery, RetryLimit, check_supply
from simulation.brick import HEIGHT, LENGTH, PITCH, STUD_HEIGHT, STUD_XY, WIDTH, add_brick
from simulation.connections import Connections, add_welds
from simulation.editor import GRID, add_plate
from planning.sequence import dependencies, enclosed_bricks
from planning.structure import Brick, Target, cells, yaw_matrix, PLATE_HALF
from robotics.verification import Tolerance, confirm, inspect
from simulation.environment import SCENE, Simulation

DEST = np.array([.21, -.06])
SUPPLY = [(.20, .05), (.245, .05), (.155, .05), (.20, .105), (.245, .105)]
OFFSET = GRIPS["width"].offset
PICK = .1065
OPEN = GRIPS["width"].opening
TORQUE = .14
MAX_PRESS = 4.0  # N, simulation abort threshold, not a hardware rating
MAX_REWORK_LOAD = .8  # N, bound the simulated pull on an engaged top brick
SEAT_BACKOFF_LOAD = 3.2  # N, leave headroom for unloading before the abort limit
STACK_LEVEL_BACKOFF_LOAD = 1.0  # N, protect the brick supporting an in-place correction
GUARDED_CORRECTION = .0015  # Use guarded seating near the 2 mm visual correction limit.
BRUSH_LOAD = .4  # N, simulated held-brick contact during a slow correction
BRUSH_DEPTH = .0001  # m
BRUSH_TIME = .020  # s, maximum time alongside the obstruction
NEIGHBOR_CLEARANCE = .00015  # m, stay within the plate's stud alignment envelope
END_GRIP_PLATE_VIEW_CLEARANCE = .0065  # m, allow for end-grip slip before the guarded press
END_GRIP_PARALLEL_VIEW_CLEARANCE = .008  # m, keep the long common seam clear
END_GRIP_HIGH_HOVER = .011  # m above seating, where a long visual descent can add slip
SEAM_RELEASE_RISE = .0001  # m, unload the fingers while opening at a tight seam
PLATE_DETAIL_CLEARANCE = .0024  # m, just above the stud tops
FIXED_TIP = np.array([-.010, 0., -.1044])  # fingertip in the SO-101 gripper mesh frame
SEQUENCES = {
    "single": ((0, 0, 0),),
    "stack": ((0, 0, 0), (0, 0, 1)),
    "tower": ((0, 0, 0), (0, 0, 1), (0, 0, 2)),
    "step": ((0, 0, 0), (0, 1, 1)),
    "bridge": ((0, -2, 0), (0, 2, 0), (0, 0, 1)),
    "rotated": ((0, 0, 0, 0),),
}


def scene(names, supply=SUPPLY, obstacles=(), cameras=(), brick_decoration=None, compliant=False,
          *, gripper_decoration=None):
    root = ET.parse(SCENE).getroot()
    include = root.find("include")
    robot = ET.parse(SCENE.parent/include.get("file")).getroot()
    robot.find("compiler").set("meshdir", str(SCENE.parent / "assets"))
    root.remove(include)
    for child in reversed(list(robot)):
        if child.tag != "equality":
            root.insert(0, child)
    root.find("option").attrib.update(timestep=".0005", cone="elliptic", impratio="5")
    if compliant:
        wrist = root.find(".//body[@name='gripper']")
        wrist_parent = next(body for body in root.iter("body") if wrist in list(body))
        stage = ET.SubElement(wrist, "body", name="compliant_fingers")
        ET.SubElement(stage, "inertial", pos="0 0 -.025187", mass=".02",
                      diaginertia=".000006 .000008 .000008")
        inertia = wrist.find("inertial")
        inertia.set("mass", ".067")
        tensor = np.fromstring(inertia.get("fullinertia"), sep=" ")
        tensor[:3] -= [.000006, .000008, .000008]
        inertia.set("fullinertia", " ".join(map(str, tensor)))
        for axis, vector in (("x", "1 0 0"), ("y", "0 1 0")):
            ET.SubElement(stage, "joint", name=f"compliance_{axis}", type="slide", axis=vector,
                          limited="true", range="-.00035 .00035", stiffness="1600", damping="5")
        jaw = wrist.find("body[@name='moving_jaw_so101_v1']")
        for element in [*wrist.findall("geom"), jaw]:
            wrist.remove(element)
            stage.append(element)
        # Preserve the original parent-child collision filters after inserting the slide body.
        contacts = root.find("contact")
        if contacts is None:
            contacts = ET.SubElement(root, "contact")
        ET.SubElement(contacts, "exclude", body1="gripper", body2="moving_jaw_so101_v1")
        ET.SubElement(contacts, "exclude", body1=wrist_parent.get("name"), body2="compliant_fingers")
    world = root.findall("worldbody")[-1]
    if gripper_decoration is not None:
        gripper_decoration(root.find(".//body[@name='gripper']"))
    for camera in cameras:
        attributes = dict(camera)
        mount = attributes.pop("mount", None)
        parent = world if mount is None else root.find(f".//body[@name='{mount}']")
        if parent is None:
            raise ValueError(f"Unknown camera mount {mount}")
        ET.SubElement(parent, "camera", attributes)
    for centre, half_size in obstacles:
        ET.SubElement(world, "geom", type="box", pos=" ".join(map(str, centre)),
                      size=" ".join(map(str, half_size)), rgba=".6 .2 .1 1")
    add_plate(world, (*DEST, HEIGHT), GRID)
    for name, xy in zip(names, supply):
        brick = add_brick(world, name, (*xy, .0001), np.pi/2)
        if brick_decoration is not None:
            brick_decoration(brick, name)
    add_welds(root, ("plate", *names))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Assembly:
    def __init__(self, instructions=((0, 0, 0),), *, target=None, supply=SUPPLY,
                 tolerance=None, obstacles=(), cameras=(), visual_check=None, visual_pose=None,
                 visual_pickup=None, visual_support=None, visual_recovery=None,
                 visual_final_align=False, brick_decoration=None, compliant=False,
                 trace_seating=False, force_guided=False, visual_interface=None,
                 visual_plate_interface=False, guide_contact=False, rework_top=False,
                 adaptive_recovery=False, spare_stock=False, visual_repair=None, checkpoint_path=None,
                 visual_seating=None):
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
        self.slot_bricks = enclosed_bricks(planned) if visual_plate_interface else set()
        self.tolerance = tolerance or (Tolerance() if target is not None else Tolerance(.5, 1.5))
        self.names = tuple(f"part{i}" for i in range(len(instructions)))
        self.initial = (self.names, tuple(self.instructions), self.grips)
        self.stock_names = (self.names + (f"part{len(self.names)}",)
                            if spare_stock and len(self.names) < min(len(supply), 5) else self.names)
        self.sim = Simulation(scene(self.stock_names, supply, obstacles, cameras, brick_decoration, compliant))
        self.compliant = compliant
        self.trace_seating = trace_seating
        self.force_guided = force_guided
        self.visual_check = visual_check
        self.visual_pose = visual_pose
        self.visual_pickup = visual_pickup
        self.visual_support = visual_support
        self.visual_recovery = visual_recovery
        self.visual_final_align = visual_final_align
        self.visual_interface = visual_interface
        self.visual_plate_interface = visual_plate_interface
        self.guide_contact = guide_contact
        self.rework_top = rework_top
        self.adaptive_recovery = adaptive_recovery
        self.visual_repair = visual_repair
        self.visual_seating = visual_seating
        self.checkpoint_path = checkpoint_path
        self.recovery_prompt = None
        if visual_interface is not None and not visual_final_align:
            raise ValueError("Wrist alignment requires final descent alignment")
        if visual_final_align and visual_pose is None:
            raise ValueError("Final descent alignment requires a held-brick estimator")
        if visual_seating is not None and (visual_pickup is None or visual_pose is None or visual_support is None):
            raise ValueError("Vision-only seating requires RGB estimates of stock, the held brick and supports")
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
        self.pending_release = None
        self.staging_exclusions = frozenset()
        self.pickup_return = None
        self.reworked_top = False
        self.operator_reworked = None
        self.rework_supports = {}
        self.guarded_placement = False
        self.seat_force = deque(maxlen=9)
        self.correction_goal = self.blocked_correction = self.brush_started = None
        self.release_gap = .09
        self.result = None
        self.phase = "ready"
        self.recovery = Recovery()
        self.deadline = np.inf
        self.last_contact = 0.
        self.next_monitor = 0.
        self.active = None
        self.completed = 0
        self.recovered_pickups = {}
        self.peak_press = self.error_mm = self.angle_deg = 0.
        self.level_load = 0.
        self.level_backoff = SEAT_BACKOFF_LOAD
        self.level_welds = frozenset()
        self.plate = m.body("plate").id
        self.links = Connections(m, ("plate", *self.stock_names), plates={self.plate: GRID})
        self.robot.stop()
        self.robot.gripping = False
        self.fingers = {m.body("compliant_fingers" if self.compliant else "gripper").id,
                        m.body("moving_jaw_so101_v1").id}
        self.seating_trace = []
        self._seen_contact = set()
        self.parts = {m.body(n).id for n in self.names}
        self.stock_parts = {m.body(n).id for n in self.stock_names}
        self.bench = self.stock_parts | {0, self.plate}
        self.allowed = np.zeros((m.nbody, m.nbody), dtype=bool)
        self.allowed[np.ix_(list(self.bench), list(self.bench))] = True

    def stock_slot(self, name):
        return self.stock_names.index(name)

    def unexpected(self):
        data, model = self.sim.data, self.sim.model
        bodies = model.geom_bodyid[data.contact.geom]
        allowed = self.allowed[bodies[:, 0], bodies[:, 1]]
        if allowed.all():
            return False
        if self.correction_goal is None:
            return True

        placed = {model.body(name).id for name in self.names[:self.completed]}
        load = 0.
        force = np.empty(6)
        normals = []
        for index in np.flatnonzero(~allowed):
            a, b = bodies[index]
            if not ((a == self.active and b in placed) or (b == self.active and a in placed)):
                return True
            contact = data.contact[index]
            if not np.isfinite(contact.dist) or contact.dist < -BRUSH_DEPTH or abs(contact.frame[2]) > .35:
                return True
            mujoco.mj_contactForce(model, data, index, force)
            load += np.linalg.norm(force[:3])
            normals.append(contact.frame[:2] * (1 if b == self.active else -1))
        if not np.isfinite(load) or load > BRUSH_LOAD:
            return True
        # Motion into the face or a brush that persists calls for unloading.
        if self.brush_started is None:
            self.brush_started = data.time
        actual = self.kin.forward(self.robot.positions[:5], np.eye(4))[:2, 3]
        remaining = self.correction_goal-actual
        length = np.linalg.norm(remaining)
        face = min(normals, key=lambda normal: normal @ remaining)
        pushing = face @ remaining < -.15*length
        blocked = pushing or data.time-self.brush_started >= BRUSH_TIME
        if blocked:
            self.blocked_correction = (load, face/np.linalg.norm(face))
        return blocked

    def contacts(self):
        for c in self.sim.data.contact:
            yield set(self.sim.model.geom_bodyid[c.geom]), frozenset(c.geom)

    def fingertip_contact(self):
        data = self.sim.data
        force = np.empty(6)
        load = 0.
        moment = np.zeros(3)
        origin = data.body(self.active).xpos
        for i, contact in enumerate(data.contact):
            bodies = self.sim.model.geom_bodyid[contact.geom]
            if self.active in bodies and self.fingers.intersection(bodies):
                mujoco.mj_contactForce(self.sim.model, data, i, force)
                load += np.linalg.norm(force[:3])
                applied = contact.frame.reshape(3, 3).T @ force[:3]
                moment += np.cross(contact.pos-origin, applied if bodies[1] == self.active else -applied)
        return load, np.linalg.norm(moment[:2])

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
            if self.phase == "rework lift":
                data = self.sim.data
                weld_ids = [edge for edge in self.links.held if self.active in self.links.pairs[edge]]
                for edge in weld_ids:
                    mask = ((data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                            & (data.efc_id == edge))
                    force = data.efc_force[mask][:3]
                    if not np.isfinite(force).all() or np.linalg.norm(force) > MAX_REWORK_LOAD:
                        raise Fault(Issue.CONNECTION, "Top-brick pull exceeded the simulated load limit")
            leveling = self.phase in ("level press", "level retract")
            fingertip = 0.
            if leveling:
                fingertip, moment = self.fingertip_contact()
                if not np.isfinite([fingertip, moment]).all():
                    raise Fault(Issue.INVALID, "Non-finite fingertip load")
                self.level_load = max(self.level_load, fingertip)
                self.peak_press = max(self.peak_press, fingertip)
                if fingertip > MAX_PRESS:
                    raise Fault(Issue.OVERLOAD, f"Insertion limit exceeded ({fingertip:.2f} N)")
            if self.phase == "level press" and self.level_welds:
                self.links.update(self.sim.data, rocking=(self.level_welds, moment))
                self.level_welds = self.level_welds.intersection(self.links.held)
            else:
                self.links.update(self.sim.data)
            if self.phase == "correction lift":
                bodies = self.sim.model.geom_bodyid[self.sim.data.contact.geom]
                touched = np.flatnonzero(np.any(bodies == self.active, axis=1)
                                         & ~np.isin(bodies, list(self.fingers)).any(axis=1))
                force = np.empty(6)
                load = 0.
                for index in touched:
                    mujoco.mj_contactForce(self.sim.model, self.sim.data, index, force)
                    load += np.linalg.norm(force[:3])
                if not np.isfinite(load) or load > BRUSH_LOAD:
                    raise Fault(Issue.COLLISION, "Correction lift did not unload the contact")
            if leveling or self.phase in ("seat", "release", "seat unload"):
                load = sum(f for pair, f in self.links.pressure.items()
                           if self.active in pair and pair <= self.bench)
                if leveling:
                    load = max(load, fingertip)
                if not np.isfinite(load):
                    raise Fault(Issue.INVALID, "Non-finite contact load")
                self.peak_press = max(load, self.peak_press)
                if self.trace_seating and self.phase == "seat":
                    self.trace_stud_contact(load)
                if guarded_seat:
                    self.seat_force.append(load)
                if load > MAX_PRESS:
                    raise Fault(Issue.OVERLOAD, f"Insertion limit exceeded ({load:.2f} N)")
                backoff = self.level_backoff if leveling else SEAT_BACKOFF_LOAD
                if guarded_seat and (load >= backoff
                                     or not leveling and self.links.connected(self.plate, self.active)):
                    jaw = self.sim.data.ctrl[5]
                    r.stop()
                    self.sim.data.ctrl[5] = jaw
                    yield
                    return
            yield

    def line(self, phase, xy, z, speed=.085, *, guarded_seat=False, retry_contact=True):
        self.phase = phase
        free = phase not in ("transfer", "align", "correct", "correction lift")
        ids = list(self.bench)
        self.allowed[self.active, ids] = self.allowed[ids, self.active] = free
        if phase == "correction lift":
            placed = [self.sim.model.body(name).id for name in self.names[:self.completed]]
            self.allowed[self.active, placed] = self.allowed[placed, self.active] = True
        r = self.robot
        end_yaw = None
        if phase == "transfer" and self.grips[self.completed] == "length":
            end_yaw = GRIPS["length"].target_roll(self.instructions[self.completed][3])
        r.start(straight(self.kin, self.sim.data.ctrl.copy(), np.r_[xy, z], r.dt, speed,
                         end_yaw=end_yaw))
        can_retry = (retry_contact and phase == "correct" and self.guide_contact and r.gripping
                     and self.completed and speed <= .012)
        if can_retry:
            self.correction_goal = xy
        try:
            yield from self.advance(guarded_seat=guarded_seat)
        except Fault as fault:
            if fault.issue != Issue.COLLISION or self.blocked_correction is None:
                raise
            load, normal = self.blocked_correction
        else:
            return
        finally:
            self.correction_goal = self.blocked_correction = self.brush_started = None

        self.recovery.retry(self, Fault(Issue.COLLISION, f"Correction blocked at {load:.2f} N"),
                            "back away from the contact, lift 1 mm, and retry from above")
        actual = self.kin.forward(r.positions[:5], np.eye(4))[:3, 3]
        clearance = max(z, actual[2])+.001
        away = actual[:2]+.0003*normal
        yield from self.line("correction lift", away, actual[2]+.0003, .004, retry_contact=False)
        self.check_grip()
        yield from self.line("correction lift", away, clearance, .004, retry_contact=False)
        self.check_grip()
        yield from self.line("correct", xy, clearance, .006, retry_contact=False)
        self.check_grip()
        yield from self.line("align", xy, z, .004, retry_contact=False)
        self.check_grip()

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
        if not self.grip_evidence():
            issue = Issue.GRASP if self.phase == "close" else Issue.DROP
            detail = ("Measured jaw position is outside the occupied grasp range"
                      if self.visual_seating is not None else "Lost grip on one or both fingers")
            raise Fault(issue, detail)
        self.last_contact = self.sim.data.time

    def grip_evidence(self):
        if self.visual_seating is not None:
            grip = GRIPS[self.grips[self.completed]]
            return grip.occupied_jaw(self.robot.positions[5])
        return self.has_grip()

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
        if self.phase in ("lift", "transfer", "rotate", "align", "correct", "reseat lift",
                          "seat unload", "correction lift", "rework lift",
                          "staging transfer", "staging lower"):
            if self.grip_evidence():
                self.last_contact = d.time
            elif d.time-self.last_contact > .016:
                detail = ("Measured jaw left the occupied grasp range during motion"
                          if self.visual_seating is not None else "Lost grip during motion")
                raise Fault(Issue.DROP, detail)
        if self.phase == "survey" or self.visual_seating is not None:
            return
        # Allow small elastic motion during seating. Never continue on a broken base.
        for j in range(self.completed):
            part = d.body(self.names[j])
            if part.id in self.staging_exclusions:
                continue
            x, y, layer, yaw = self.instructions[j]
            target = np.r_[DEST + np.array([x, y])*PITCH, (layer+1)*HEIGHT]
            rotation = part.xmat.reshape(3, 3) @ yaw_matrix(yaw).T
            if not self.links.connected(self.plate, part.id):
                raise Fault(Issue.DISTURBED, f"Previously placed brick {j+1} detached")
            if part.id in self.rework_supports:
                position, axes = self.rework_supports[part.id]
                relative = axes.T @ part.xmat.reshape(3, 3)
                if (np.linalg.norm(part.xpos-position) > .00035
                        or np.trace(relative) < 1+2*np.cos(np.deg2rad(.75))):
                    raise Fault(Issue.DISTURBED, f"Support {j+1} moved during top-brick rework")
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
            if self.visual_support is None:
                actual = self.sim.data.body(self.names[j]).xmat.reshape(3, 3)
            else:
                actual = self.visual_support(Brick(sx, sy, sl, angle))[:3, :3]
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

    def placement_observation(self, index, guess, yaw, *, use_wrist=False):
        if not use_wrist:
            try:
                return self.visual_pose(self, index, guess, yaw)
            except Fault as fault:
                if fault.issue != Issue.VISION or not self.visual_plate_interface:
                    raise
                try:
                    return self.held_wrist_observation(index, guess, fixed_depth=False)
                except ValueError as exc:
                    raise fault from exc
        try:
            return self.held_wrist_observation(index, guess, fixed_depth=True)
        except ValueError as exc:
            print(f"Side placement wrist view withheld: {exc}", flush=True)
        return self.visual_pose(self, index, guess, yaw)

    def held_wrist_observation(self, index, guess, *, fixed_depth):
        wrist = self.kin.forward(self.robot.positions[:5], np.eye(4))
        grip = GRIPS[self.grips[index]]
        centre = wrist[:3, 3]+wrist[:3, :3] @ [grip.carry_offset, 0., -PICK-grip.slip]
        if fixed_depth:
            centre[2] = guess[2]
        held, _ = self.visual_interface(self, index, None, centre)
        return held

    def observe_stock(self, slot, guess, yaw):
        """Recapture at a stationary pickup or lift checkpoint."""
        for attempt in range(3):
            try:
                return self.visual_pickup(self, slot, guess, yaw)
            except Fault as fault:
                if fault.issue != Issue.VISION or attempt == 2:
                    raise
                self.recovery.record(self, fault, "wait for a fresh pickup or lift view")
                yield from self.advance(.10)

    def observe_placement(self, index, guess, yaw, *, use_wrist=False):
        for attempt in range(3):
            try:
                return self.placement_observation(index, guess, yaw, use_wrist=use_wrist)
            except Fault as fault:
                if fault.issue != Issue.VISION or attempt == 2:
                    raise
                self.recovery.record(self, fault, "hold the brick and recapture alignment")
                yield from self.advance(.05)

    def observe_detached(self, slot):
        """Require a settled re-pick pose in two separate RGB captures."""
        first = self.visual_recovery(self, slot, None)
        yield from self.advance(.10)
        second = self.visual_recovery(self, slot, first)
        yaw_delta = abs((second[3]-first[3]+90) % 180-90)
        if np.linalg.norm(second[:3]-first[:3]) > .0005 or yaw_delta > 2.:
            raise Fault(Issue.VISION, "Detached brick moved between RGB recovery captures")
        return second

    def recapture_stock(self, slot):
        if not self.adaptive_recovery:
            return (yield from self.observe_detached(slot))
        for attempt in range(3):
            try:
                return (yield from self.observe_detached(slot))
            except Fault as fault:
                if fault.issue != Issue.VISION or attempt == 2:
                    raise
                self.recovery.record(self, fault, "clear the supply view and recapture detached stock")
                if attempt == 0:
                    yield from self.park_for_view()
                yield from self.advance(.10)

    def select_part(self, i):
        self.active = self.sim.model.body(self.names[i]).id
        for finger in self.fingers:
            self.allowed[finger, :] = self.allowed[:, finger] = False
            self.allowed[finger, self.active] = self.allowed[self.active, finger] = True

    def place(self, i):
        r = self.robot
        x, y, layer, yaw = self.instructions[i]
        self.select_part(i)
        self.phase = "approach"
        if self.visual_seating is None:
            centre = check_supply(self)
        if self.visual_pickup is None:
            part = self.sim.data.body(self.active)
            angle = np.arctan2(part.xmat[3], part.xmat[0])
        else:
            slot = self.stock_slot(self.names[i])
            recovered = self.recovered_pickups.get(slot)
            if recovered is None:
                seen = yield from self.observe_stock(slot, np.r_[self.supply[slot], 0.], 90)
            else:
                seen = self.visual_recovery(self, slot, recovered)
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
        self.pickup_return = source
        side = grip.direction(grip.target_roll(yaw))
        destination = DEST + np.array([x, y])*PITCH - grip.offset*side
        q = self.kin.vertical(np.r_[source, .158], r.positions[:5], roll)
        r.start(approach(self, np.r_[q, grip.opening], source, roll))
        yield from self.advance()
        if self.visual_seating is None:
            current = check_supply(self)
        if self.visual_pickup is not None:
            if recovered is None:
                rechecked = yield from self.observe_stock(slot, np.r_[centre, 0.], np.rad2deg(angle))
                current = rechecked[:2]
                if self.visual_seating is not None:
                    yaw_change = abs((rechecked[3]-seen[3]+90) % 180-90)
                    if abs(rechecked[2]-seen[2]) > .0005 or yaw_change > 3.:
                        raise Fault(Issue.GRASP, "Supply height or orientation moved during approach")
            else:
                current = self.visual_recovery(self, slot, seen)[:2]
        initial_stock = seen[:2] if self.visual_seating is not None else centre
        if np.linalg.norm(current - initial_stock) > .0005:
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
            seen = yield from self.observe_stock(slot, np.r_[centre, .158-PICK], np.rad2deg(angle))
            if seen[2] < .04:
                raise Fault(Issue.VISION, "Camera did not confirm the held brick's lift height")
            if self.visual_seating is not None:
                self.check_grip()
                if np.linalg.norm(seen[:2]-centre) > .012 or abs(seen[2]-(.158-PICK)) > .012:
                    raise Fault(Issue.VISION, "Lifted brick is outside the expected gripper region")
                print("Pickup confirmed by jaw position and RGB lift", flush=True)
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
        footprint = cells(x, y, yaw//90)
        slot_brick = Brick(x, y, layer, yaw) in self.slot_bricks
        seams = []
        for j, (sx, sy, sl, angle) in enumerate(self.instructions[:i]):
            if sl != layer:
                continue
            neighbor = cells(sx, sy, angle//90)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if any((a+dx, b+dy) in neighbor for a, b in footprint):
                    seams.append((j, dx, dy))
        adjacent_faces = {(dx, dy) for _, dx, dy in seams}
        crosswise_faces = {(dx, dy) for j, dx, dy in seams if self.instructions[j][3] != yaw}
        narrow_slot = self.visual_pose is None and any(
            (dx, dy) in crosswise_faces and (-dx, -dy) in crosswise_faces
            for dx, dy in ((1, 0), (0, 1)))
        end_grip_beside_brick = self.visual_plate_interface and layer == 0 and lengthwise and bool(seams)
        slot_side = end_grip_beside_brick and any(
            Brick(*self.instructions[j]) in self.slot_bricks for j, _, _ in seams)
        if end_grip_beside_brick:
            # Use available clearance in the plate studs to leave the occupied side clear.
            away = -np.sum(list(adjacent_faces), axis=0)
            distance = np.linalg.norm(away)
            if distance:
                target += NEIGHBOR_CLEARANCE*away/distance
        # Use measured support drift for upper layers, not a nominal grid alone.
        support_indices = [j for j, (sx, sy, sl, angle) in enumerate(self.instructions[:i])
                           if sl == layer-1 and footprint & cells(sx, sy, angle//90)]
        supports = []
        for j in support_indices:
            sx, sy, sl, orientation = self.instructions[j]
            observed = (self.sim.data.body(self.names[j]).xpos if self.visual_support is None else
                        self.visual_support(Brick(sx, sy, sl, orientation))[:3, 3])
            supports.append(observed - np.r_[DEST + np.array([sx, sy])*PITCH, (sl+1)*HEIGHT])
        if supports:
            drift = np.mean(supports, axis=0)
            target += drift[:2]
            height += drift[2]
        clearance = .008 if lengthwise else .005
        if lengthwise and self.guarded_placement and not slot_side:
            # Keep the carried brick above adjacent studs during lateral correction.
            clearance += .006
        if narrow_slot:
            clearance += .020
        hover = PICK+height+clearance
        yield from self.line("align", destination, hover, speed)
        self.check_grip()
        part = self.sim.data.body(self.names[i])
        if narrow_slot:
            for _ in range(2):
                axis = part.xmat.reshape(3, 3)[:, 0]
                error = (np.deg2rad(yaw) - np.arctan2(axis[1], axis[0]) + np.pi/2) % np.pi - np.pi/2
                if abs(error) < np.deg2rad(.1):
                    break
                goal = self.sim.data.ctrl.copy()
                goal[4] += error
                r.move(goal)
                yield from self.advance()
                self.check_grip()
            # Align above the studs, then measure again after the long descent
            # from transport height. Use the observed faces to center the seam.
            hover -= .012
            lower = target-.00018
            upper = target+.00018
            pose = part.xmat.reshape(3, 3)
            extents = np.abs(pose[:2]) @ [LENGTH/2, WIDTH/2, HEIGHT/2]
            for j, dx, dy in seams:
                if self.instructions[j][3] == yaw:
                    continue
                neighbor = self.sim.data.body(self.names[j])
                rotation = neighbor.xmat.reshape(3, 3)
                half = np.abs(rotation[:2]) @ [LENGTH/2, WIDTH/2, HEIGHT/2]
                axis = 0 if dx else 1
                sign = dx or dy
                center = neighbor.xpos[axis] + (rotation[axis, 2]-pose[axis, 2])*HEIGHT/2
                bound = center-sign*(half[axis]+extents[axis]+.00004)
                if sign > 0:
                    upper[axis] = min(upper[axis], bound)
                else:
                    lower[axis] = max(lower[axis], bound)
            target = np.clip(np.clip(target, lower, upper), target-.00018, target+.00018)
            destination += target - part.xpos[:2]
            yield from self.line("correct", destination, hover, .012)
            self.check_grip()
        target += self.support_shift(i)
        # Correct the actual slip, then infer the descent from the brick bottom.
        predicted = np.r_[target, hover - PICK]
        if self.visual_pose is None:
            measured = part.xpos
        else:
            try:
                measured = yield from self.observe_placement(i, predicted, yaw)
                if np.linalg.norm(target-measured[:2]) > .002:
                    raise Fault(Issue.ALIGN, "Initial observation outside the visual correction envelope")
            except Fault as fault:
                if fault.issue not in (Issue.VISION, Issue.ALIGN):
                    raise
                self.recovery.retry(self, Fault(Issue.ALIGN, str(fault)),
                                    "raise the held brick and take a second observation")
                hover += .004
                if self.adaptive_recovery:
                    yield from self.recovery_line("align", destination, hover, .012, carried=True)
                else:
                    yield from self.line("align", destination, hover, .012)
                self.check_grip()
                predicted[2] += .004
                measured = yield from self.observe_placement(i, predicted, yaw)
            if slot_side:
                measured = yield from self.observe_placement(i, measured, yaw, use_wrist=True)
        correction = target - measured[:2]
        if self.visual_pose is not None and np.linalg.norm(correction) > .002:
            raise Fault(Issue.ALIGN, "Visual correction exceeds 2 mm envelope")
        if self.visual_pose is not None and np.linalg.norm(correction) > GUARDED_CORRECTION:
            self.guarded_placement = True
        destination = destination + correction
        yield from self.line("correct", destination, hover, .012)
        self.check_grip()
        alignment_limit = .00010 if narrow_slot else .00025
        while True:
            if self.visual_pose is None:
                measured = part.xpos
            else:
                measured = yield from self.observe_placement(
                    i, measured + np.r_[correction, 0], yaw, use_wrist=slot_side)
            error = target - measured[:2]
            if np.linalg.norm(error) <= alignment_limit:
                break
            if np.linalg.norm(error) > .002:
                raise Fault(Issue.ALIGN, "Correction exceeds 2 mm envelope")
            self.recovery.retry(self, Fault(Issue.ALIGN, f"Residual error above {alignment_limit*1000:.2f} mm"),
                                "measure and realign at reduced speed",
                                stage="hover alignment" if self.adaptive_recovery and self.visual_pose else None,
                                limit=2)
            destination += error
            yield from self.line("correct", destination, hover, .006)
            self.check_grip()
            correction = error
        depth = hover + height - measured[2]
        long_parallel_seam = False
        if narrow_slot:
            hover = depth+.0024
            yield from self.line("align", destination, hover, .008)
            self.check_grip()
            destination += target-part.xpos[:2]
            yield from self.line("correct", destination, hover, .006)
            self.check_grip()
            measured = part.xpos
            depth = hover+height-measured[2]
        elif self.visual_final_align:
            # Take the last measurement higher when a long descent could let
            # the end-gripped brick slip into the plate before the press.
            long_end_grip_descent = (end_grip_beside_brick and not slot_side
                                     and hover-depth > END_GRIP_HIGH_HOVER)
            edge = any(cell in (-PLATE_HALF, PLATE_HALF-1) for stud in footprint for cell in stud)
            edge_end_grip = edge and end_grip_beside_brick and not slot_side
            long_parallel_seam = long_end_grip_descent and edge_end_grip and any(
                self.instructions[j][3] == yaw and (dx if yaw else dy) for j, dx, dy in seams)
            final_clearance = (END_GRIP_PLATE_VIEW_CLEARANCE
                               if long_end_grip_descent or edge_end_grip else None)
            if long_parallel_seam:
                final_clearance = END_GRIP_PARALLEL_VIEW_CLEARANCE
            # An exposed edge brick can use the same close observation as a
            # single brick. Future placements do not obstruct this descent.
            if layer == 0 and not seams and edge:
                final_clearance = PLATE_DETAIL_CLEARANCE
            destination, hover, measured = yield from self.align_above_studs(
                i, yaw, destination, hover, depth, target, measured, use_wrist=slot_side,
                clearance=final_clearance)
            depth = hover+height-measured[2]
            # At an edge seam, use the upper wrist view and leave the last descent
            # to the guarded press. A lateral correction lower down can hit the seam.
            plate_refinement = (layer == 0 and self.visual_plate_interface and not long_end_grip_descent
                                and (self.visual_seating is not None or edge_end_grip
                                     or np.linalg.norm(target-measured[:2]) > .00015))
            if self.visual_interface is not None and (len(support_indices) == 1 or plate_refinement):
                support = support_indices[0] if support_indices else None
                destination, hover, depth, target, height, measured = yield from self.align_wrist_interface(
                    i, support, destination, hover, depth, measured, target, height,
                    include_low_view=not edge_end_grip)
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
            if end_grip_beside_brick:
                # Compensate end-grip slip along the seam without moving into a neighbor.
                bias = .00025*side if all(side @ face <= 0 for face in adjacent_faces) else 0.
        if self.visual_pose is not None:
            # Leave clearance for depth uncertainty. Contact and the existing
            # connection check still decide whether the brick seated.
            depth += .0003
        if self.visual_seating is not None:
            destination, depth = yield from self.seat_from_rgb(
                destination, depth, hover, bias, target, height, yaw, lengthwise)
        elif narrow_slot:
            # Stop driving as soon as the narrow insertion has latched.
            yield from self.line("seat", destination+bias, depth-.0004, .006, guarded_seat=True)
            stop_z = self.kin.forward(self.sim.data.ctrl[:5], np.eye(4))[2, 3]
            if self.links.connected(self.plate, self.active):
                depth = stop_z+.0004
            else:
                raise Fault(Issue.CONNECTION, "Narrow insertion did not engage the studs")
        elif (end_grip_beside_brick or slot_brick or self.guarded_placement
              or (self.force_guided and self.visual_pose is not None)):
            destination, depth = yield from self.contact_seat(
                destination, depth, hover, bias, target, height, yaw, measured, lengthwise)
        elif self.adaptive_recovery and self.visual_pose is not None:
            # Keep the ordinary press shape. Switch to the guarded routine
            # only if it meets significant resistance before latching.
            yield from self.line("seat", destination+bias, depth-.0004,
                                 .004 if lengthwise else .01, guarded_seat=True)
            if self.links.connected(self.plate, self.active):
                depth = self.kin.forward(self.sim.data.ctrl[:5], np.eye(4))[2, 3]+.0004
            else:
                destination, depth = yield from self.contact_seat(
                    destination, depth, hover, bias, target, height, yaw, measured, lengthwise,
                    already_pressed=True)
        else:
            yield from self.line("seat", destination+bias, depth-.0004, .004 if lengthwise else .01)
        if lengthwise:
            self.sim.jaw_limit = TORQUE
        self.phase = "release"
        r.gripping = False
        cleared = destination - .001*side
        self.last_seat = (target, height, cleared, depth, side)
        self.pending_release = i
        # A full opening here hits neighbouring studs. Clear the fixed jaw first.
        yield from self.release_jaws(lift=long_parallel_seam)
        while self.visual_seating is None and not self.links.connected(self.plate, self.active):
            yield from self.retry_seat(part, target, height, destination, depth, lift_release=long_parallel_seam)
        yield from self.line("clear", cleared, depth-.0004, .012)
        yield from self.line("retract", cleared, .158)
        yield from self.verify_release(i)

    def verify_release(self, index):
        if self.visual_seating is not None:
            yield from self.verify_from_rgb(index+1)
        else:
            if self.visual_check is not None:
                yield from self.visual_check(self, index+1)
            self.verify(index+1)
        self.pending_release = None

    def verify_from_rgb(self, count):
        self.result = yield from self.visual_seating(self, count)
        self.error_mm, self.angle_deg = self.result.mm, self.result.degrees
        self.completed = count

    def seat_from_rgb(self, destination, depth, hover, bias, target, height, yaw, lengthwise):
        """Press to a bounded depth, then react to a new image while holding the brick."""
        guess = np.r_[target, height]
        for attempt in range(2):
            # The simulator still enforces its independent overload stop; no
            # press-success signal comes from a simulated bond or contact load.
            yield from self.line("seat", destination+bias, depth-.0004, .004)
            self.check_grip()
            try:
                observed = yield from self.observe_placement(self.completed, guess, yaw)
            except Fault as exc:
                if exc.issue != Issue.VISION:
                    raise
                fault = exc
            else:
                lateral = np.linalg.norm(observed[:2]-target)
                gap = observed[2]-height
                if lateral <= .0005 and abs(gap) <= .00045:
                    return destination, depth
                fault = Fault(Issue.ALIGN, f"Held brick near seat: {lateral*1000:.2f} mm lateral, "
                              f"{gap*1000:+.2f} mm height error")

            self.recovery.record(self, fault, "unload vertically and recheck from above")
            yield from self.line("seat unload", destination+bias, hover, .004)
            self.check_grip()
            if attempt:
                raise fault
            checkpoint = guess + [0., 0., hover-depth+.0004]
            estimate = None
            if self.visual_interface is not None:
                try:
                    estimate, _ = self.visual_interface(self, self.completed, None, checkpoint)
                except ValueError:
                    pass
            if estimate is None:
                estimate = yield from self.observe_placement(self.completed, checkpoint, yaw)
            correction = target-estimate[:2]
            measured_depth = hover+height-estimate[2]+.0003+(.0006 if lengthwise else 0.)
            if np.linalg.norm(correction) > .0008 or abs(measured_depth-depth) > .0008:
                raise Fault(Issue.ALIGN, "Fresh RGB correction is outside the bounded seating retry")
            if np.linalg.norm(correction) > .00015:
                destination = destination + correction
                yield from self.line("correct", destination+bias, hover, .006)
                self.check_grip()
            # A retry may correct the pose or shorten the stroke, but cannot press deeper.
            depth = max(depth, measured_depth)

    def align_above_studs(self, index, yaw, destination, hover, depth, target, measured, *,
                          use_wrist=False, clearance=None):
        """Measure carriage slip closer to seating while still clear of the studs."""
        if clearance is None:
            clearance = PLATE_DETAIL_CLEARANCE if len(self.instructions) == 1 else .0035
        checkpoint = min(hover, depth+clearance)
        if hover-checkpoint < .0003:
            return destination, hover, measured
        predicted = measured + np.array([0., 0., checkpoint-hover])
        yield from self.line("align", destination, checkpoint, .008)
        self.check_grip()
        observed = yield from self.observe_placement(index, predicted, yaw, use_wrist=use_wrist)
        drift = observed-predicted
        if self.adaptive_recovery and (np.linalg.norm(drift[:2]) > .0008
                or abs(drift[2]) > .0008 or np.linalg.norm(target-observed[:2]) > .0007):
            destination, predicted, observed = yield from self.recheck_final_alignment(
                index, yaw, destination, checkpoint, target, predicted, use_wrist=use_wrist)
        drift = observed-predicted
        if np.linalg.norm(drift[:2]) > .0008 or abs(drift[2]) > .0008:
            raise Fault(Issue.ALIGN, "Final descent disagrees with the prior camera pose")
        correction = target-observed[:2]
        if np.linalg.norm(correction) > .0007:
            raise Fault(Issue.ALIGN, "Final descent correction exceeds 0.7 mm")
        correction_mm = np.linalg.norm(correction)*1000
        if correction_mm > .15:
            destination = destination + correction
            yield from self.line("correct", destination, checkpoint, .006)
            self.check_grip()
            observed = yield from self.observe_placement(
                index, observed + np.r_[correction, 0.], yaw, use_wrist=use_wrist)
            if np.linalg.norm(target-observed[:2]) > .0004:
                raise Fault(Issue.ALIGN, "Final stud alignment did not converge")
        print(f"Final alignment observed {correction_mm:.3f} mm lateral error", flush=True)
        return destination, checkpoint, observed

    def recheck_final_alignment(self, index, yaw, destination, checkpoint, target, predicted, *, use_wrist):
        fault = Fault(Issue.ALIGN, "Final descent disagrees with the earlier pose")
        self.recovery.retry(self, fault, "lift to a screened view and recapture final alignment",
                            stage="final alignment view")
        high = checkpoint+.004
        rise = np.array([0., 0., high-checkpoint])
        yield from self.recovery_line("align", destination, high, .008, carried=True)
        self.check_grip()
        high_pose = yield from self.observe_placement(index, predicted+rise, yaw, use_wrist=use_wrist)
        correction = target-high_pose[:2]
        if np.linalg.norm(correction) > .0015 or abs(high_pose[2]-(predicted+rise)[2]) > .001:
            raise fault
        if np.linalg.norm(correction) > .0001:
            destination = destination+correction
            yield from self.recovery_line("correct", destination, high, .006, carried=True)
            self.check_grip()
            high_pose = yield from self.observe_placement(
                index, high_pose+np.r_[correction, 0.], yaw, use_wrist=use_wrist)
        yield from self.recovery_line("align", destination, checkpoint, .008, carried=True)
        self.check_grip()
        predicted = high_pose-rise
        observed = yield from self.observe_placement(index, predicted, yaw, use_wrist=use_wrist)
        return destination, predicted, observed

    def align_wrist_interface(self, index, support, destination, hover, depth, measured, target, height,
                              *, include_low_view=True):
        """Check the mating surfaces while clear of the studs."""
        observed = False
        for clearance in (.0035, .0024) if include_low_view else (.0035,):
            checkpoint = min(hover, depth+clearance)
            if hover-checkpoint >= .0002:
                yield from self.line("align", destination, checkpoint, .006)
                self.check_grip()
                measured = measured + np.r_[0., 0., checkpoint-hover]
                hover = checkpoint
            try:
                held, goal = self.visual_interface(self, index, support, measured)
            except ValueError as exc:
                print(f"Low wrist view withheld: {exc}", flush=True)
                if observed:
                    break
                continue
            if support is None:
                goal[:2] = target
            correction = goal-held
            if np.linalg.norm(correction[:2]) > .0007 or abs(hover+correction[2]-depth) > .0008:
                print("Low wrist estimate outside final correction envelope", flush=True)
                break
            if np.linalg.norm(correction[:2]) > .00006:
                destination = destination + correction[:2]
                yield from self.line("correct", destination, hover, .004)
                self.check_grip()
                measured = held + np.r_[correction[:2], 0.]
            else:
                measured = held
            depth = hover+correction[2]
            target, height = goal[:2], goal[2]
            observed = True
        return destination, hover, depth, target, height, measured

    def contact_seat(self, destination, depth, hover, bias, target, height, yaw, measured, lengthwise,
                     *, already_pressed=False):
        """Use the contact normal for lateral jams and reobserve uncertain depth."""
        xy = destination.copy()
        fault = Fault(Issue.CONNECTION, "Guarded press did not engage the studs")
        for attempt in range(3):
            if attempt:
                yield from self.line("correct", xy, hover, .006)
                self.check_grip()
            if attempt or not already_pressed:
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
                step = .0002 if self.force_guided else .0004
                xy += step * reaction/magnitude
            else:
                estimate = yield from self.observe_placement(self.completed, measured, yaw)
                correction = target-estimate[:2]
                new_depth = hover+height-estimate[2]+.0003+(.0006 if lengthwise else 0.)
                if (np.linalg.norm(correction) > .0008 or abs(new_depth-depth) > .0008
                        or (np.linalg.norm(correction) < .0001 and abs(new_depth-depth) < .0001)):
                    raise Fault(Issue.CONNECTION, "Fresh camera estimate did not justify a bounded retry")
                xy = actual[:2]-bias+correction
                depth = new_depth
                measured = estimate + np.r_[correction, 0.]
        raise fault

    def trace_stud_contact(self, load):
        """Record simulator truth for diagnosis only, never for motion decisions."""
        frame, model = self.sim.data, self.sim.model
        contacts = {}
        for contact in frame.contact:
            bodies = set(model.geom_bodyid[contact.geom])
            if self.active in bodies and bodies <= self.bench:
                for support in bodies - {self.active, 0}:
                    touching = tuple(model.geom(g).name or mujoco.mjtGeom(model.geom_type[g]).name
                                     for g in contact.geom)
                    contacts.setdefault(support, set()).add(touching)
        held = frame.body(self.active)
        levels = ["first contact"]
        if load >= .5:
            levels.append("load rise")
        if load > MAX_PRESS:
            levels.append("abort")
        for support, touching in contacts.items():
            events = [level for level in levels if (self.active, support, level) not in self._seen_contact]
            if not events:
                continue
            lower = frame.body(support)
            axes = lower.xmat.reshape(3, 3)
            rotation = axes.T @ held.xmat.reshape(3, 3)
            relative = axes.T @ (held.xpos-lower.xpos)
            sockets = STUD_XY @ rotation[:2, :2].T + relative[:2]
            studs = GRID if support == self.plate else STUD_XY
            gaps = np.linalg.norm(sockets[:, None]-studs, axis=2).min(axis=1)*1000
            yaw = np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
            for level in events:
                self._seen_contact.add((self.active, support, level))
                self.seating_trace.append(dict(
                    brick=self.completed+1, support=lower.name, event=level,
                    time_s=float(frame.time), load_n=float(load), contact_geoms=sorted(touching),
                    lateral_mm=(relative[:2]*1000).tolist(),
                    depth_error_mm=float((relative[2]-HEIGHT)*1000),
                    yaw_error_deg=float((yaw+45) % 90-45),
                    tilt_deg=float(np.rad2deg(np.arccos(np.clip(rotation[2, 2], -1, 1)))),
                    nearest_stud_mm=gaps.tolist()))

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

    def release_jaws(self, *, lift):
        if not lift:
            yield from self.jaw(self.release_gap)
            return
        # Start opening from the measured jaw angle so the old squeeze command
        # does not load the new connection while the wrist begins to unload.
        robot = self.robot
        start = self.sim.data.ctrl
        start[5] = robot.positions[5].clip(*robot.limits[5])
        wrist = self.kin.forward(start[:5], np.eye(4))[:3, 3]
        wrist[2] += SEAM_RELEASE_RISE
        roll = GRIPS["length"].target_roll(self.instructions[self.completed][3])
        goal = self.kin.vertical(wrist, start[:5], roll)
        robot.move(np.r_[goal, self.release_gap], speed=1.4)
        yield from self.advance(.85)

    def retry_seat(self, part, target, height, destination, depth, *, counted=False, lift_release=False):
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
        yield from self.release_jaws(lift=lift_release)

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
        if self.visual_pickup is not None and self.visual_recovery is not None:
            slot = self.stock_slot(self.names[self.completed])
            self.recovered_pickups[slot] = yield from self.recapture_stock(slot)

    def motion_probe(self):
        """Make an isolated dynamic copy for screening recovery motion."""
        probe = copy(self)
        probe.sim = copy(self.sim)
        probe.sim.model = copy(self.sim.model)
        probe.sim.data = mujoco.MjData(probe.sim.model)
        mujoco.mj_copyData(probe.sim.data, probe.sim.model, self.sim.data)
        probe.robot = self.robot.for_sim(probe.sim)
        probe.links = copy(self.links)
        probe.links.model = probe.sim.model
        probe.links.held = self.links.held.copy()
        probe.links.timer = self.links.timer.copy()
        probe.recovery = copy(self.recovery)
        probe.recovery.events = self.recovery.events.copy()
        probe.recovery.attempts = self.recovery.attempts.copy()
        probe.recovery.retry_baseline = self.recovery.retry_baseline.copy()
        probe.recovery.log_events = False
        probe.recovered_pickups = self.recovered_pickups.copy()
        probe.rework_supports = self.rework_supports.copy()
        probe.allowed = self.allowed.copy()
        probe.seat_force = self.seat_force.copy()
        probe.seating_trace = []
        probe._seen_contact = set()
        return probe

    def recovery_line(self, phase, xy, height, speed, *, carried=False, allow_pick=False,
                      end_yaw=None):
        """Screen a stationary approach or a loaded path away from the build."""
        path = straight(self.kin, self.sim.data.ctrl.copy(), np.r_[xy, height],
                        self.robot.dt, speed, end_yaw=end_yaw)
        if not clear(self, path, carried=carried, allow_pick=allow_pick):
            raise Fault(Issue.COLLISION, f"{phase} path is obstructed")
        self.phase = phase
        self.robot.start(path)
        yield from self.advance()

    def stage_carried(self, grip=None):
        """Return an unconnected brick to its pickup area before opening the jaw."""
        if self.pickup_return is None or self.links.connected(self.plate, self.active):
            raise Fault(Issue.CONNECTION, "Only an unconnected held brick can return to stock")
        self.check_grip()
        jaw = self.sim.data.ctrl[5]
        self.robot.stop()
        self.sim.data.ctrl[5] = jaw
        source = self.pickup_return
        start = self.kin.forward(self.sim.data.ctrl[:5], np.eye(4))[:3, 3]
        if start[2] < .158:
            # The loaded vertical escape is screened in the isolated dynamic copy.
            # Close mating contact may persist momentarily before the upward motion clears it.
            if self.phase in ("seat", "seat unload"):
                yield from self.line("seat unload", start[:2], min(.158, start[2]+.002),
                                     .006, retry_contact=False)
            yield from self.line("seat unload", start[:2], .158, .055, retry_contact=False)
        self.check_grip()
        # The RGB re-pick can handle a different yaw. Keep the carried brick steady on return.
        bench = list(self.bench)
        self.allowed[self.active, bench] = self.allowed[bench, self.active] = False
        height = max(.158, start[2])
        transfer = straight(self.kin, self.sim.data.ctrl.copy(), np.r_[source, height], self.robot.dt, .085)
        if not clear(self, transfer, carried=True):
            if not self.adaptive_recovery:
                raise Fault(Issue.COLLISION, "staging transfer path is obstructed")
            transfer = self.staging_detour(source, height)
        self.phase = "staging transfer"
        self.robot.start(transfer)
        yield from self.advance()
        # A small change in grip height can leave the brick resting on its stock surface.
        self.allowed[self.active, 0] = self.allowed[0, self.active] = True
        yield from self.recovery_line("staging lower", source, PICK+.006, .04, carried=True)
        self.check_grip()
        self.phase = "staging release"
        self.robot.gripping = False
        self.sim.jaw_limit = TORQUE
        grip = GRIPS[self.grips[self.completed]] if grip is None else grip
        yield from self.jaw(grip.release)
        check_supply(self)
        yield from self.retreat(verify_prefix=not self.staging_exclusions)

    def staging_detour(self, source, height):
        start = self.sim.data.ctrl.copy()
        origin = self.kin.forward(start[:5], np.eye(4))[:3, 3]
        for xy in ((origin[:2]+source)/2, source):
            try:
                up = straight(self.kin, start, np.r_[xy, max(.185, height+.02)], self.robot.dt, .045)
                across = straight(self.kin, up[-1], np.r_[source, height], self.robot.dt, .06)
            except ValueError:
                continue
            route = np.vstack((up, across))
            if clear(self, route, carried=True):
                return route
        raise Fault(Issue.COLLISION, "Loaded return routes are obstructed")

    def recover_carried(self, fault):
        """Stage and re-pick after persistent alignment or unloaded seating trouble."""
        if (self.visual_recovery is None or not self.robot.gripping
                or self.completed >= len(self.names)
                or self.phase not in ("lift", "transfer", "rotate", "align", "correct", "seat",
                                      "seat unload", "correction lift", "reseat lift")
                or self.links.connected(self.plate, self.active)):
            raise fault
        probe = self.motion_probe()
        try:
            for _ in probe.stage_carried():
                pass
        except (Fault, ValueError) as exc:
            raise Fault(fault.issue, f"Stock return screen rejected during {probe.phase} ({exc})") from exc
        issue = Issue.ALIGN if fault.issue in (Issue.VISION, Issue.MOTION) else fault.issue
        self.recovery.retry(self, Fault(issue, str(fault)), "return to stock and re-pick from RGB",
                            stage="return to stock")
        yield from self.stage_carried()
        slot = self.stock_slot(self.names[self.completed])
        self.recovered_pickups[slot] = yield from self.recapture_stock(slot)
        if not self.staging_exclusions and (fault.issue in (Issue.ALIGN, Issue.CONNECTION)
                                            or self.adaptive_recovery):
            changed = self.try_alternate_grip(fault, self.recovered_pickups[slot])
            if self.adaptive_recovery and not changed:
                self.replan_remaining(fault)

    def try_alternate_grip(self, fault, observation, *, require_final_pose=False):
        """Screen the alternate grip and rehearse its placement before committing."""
        from robotics.access import AccessCheck, Candidate

        index = self.completed
        alternate = "length" if self.grips[index] == "width" else "width"
        supply = [self.supply[self.stock_slot(name)] for name in self.names]
        supply[index] = observation[:2]
        access = AccessCheck(len(self.names), supply)
        order = tuple(Brick(*row) for row in self.instructions)
        candidate = Candidate(self.grips[:index], self.sim.data.ctrl.copy(), 0.)
        try:
            candidate = access.screen(order[:index+1], alternate, candidate, pickup_yaw=observation[3])
            for j in range(index+1, len(order)):
                candidate = access.screen(order[:j+1], self.grips[j], candidate)
            probe = self.motion_probe()
            probe.grips = candidate.grips
            # Simulator feedback is used in this rehearsal. Live motion still uses the RGB callbacks.
            probe.rehearse_next()
            if require_final_pose and (reason := inspect(probe, probe.completed).reason):
                raise ValueError(reason)
        except (Fault, ValueError) as exc:
            self.recovery.record(self, fault, f"retain planned grip after alternate screen ({exc})")
            return False
        self.grips = candidate.grips
        self.recovery.record(self, fault, f"use screened {alternate} grip for the replacement")
        return True

    def apply_order(self, order, grips=None):
        self.names = tuple(self.names[i] for i in order)
        self.instructions = [self.instructions[i] for i in order]
        self.grips = tuple(self.grips[i] for i in order) if grips is None else tuple(grips)

    def replan_remaining(self, fault):
        """Screen a different next placement without reordering the verified prefix."""
        from robotics.access import AccessCheck, Candidate

        index = self.completed
        if len(self.names)-index < 2:
            return False
        fixed = tuple(range(index))
        bricks = tuple(Brick(*row) for row in self.instructions)
        graph = dependencies(self.target)
        for order in permutations(range(index, len(bricks))):
            if order[0] == index:
                continue
            indices = fixed + order
            goals = tuple(bricks[i] for i in indices)
            if any(not graph[goals[j]].keys() <= set(goals[:j]) for j in range(index, len(goals))):
                continue
            slots = [self.stock_slot(self.names[i]) for i in indices]
            observations = [self.recovered_pickups.get(slot) for slot in slots]
            supply = [self.supply[slot] if pose is None else pose[:2]
                      for slot, pose in zip(slots, observations, strict=True)]
            access = AccessCheck(len(goals), supply)
            candidates = [Candidate(self.grips[:index], self.sim.data.ctrl.copy(), 0.)]
            for j in range(index, len(goals)):
                next_routes = []
                yaw = 90. if observations[j] is None else observations[j][3]
                for grip in GRIPS:
                    for candidate in candidates:
                        try:
                            route = access.screen(goals[:j+1], grip, candidate, pickup_yaw=yaw)
                        except ValueError:
                            continue
                        next_routes.append(route)
                        break
                candidates = sorted(next_routes, key=lambda c: c.score, reverse=True)
                if not candidates:
                    break
            for candidate in candidates:
                probe = self.motion_probe()
                probe.apply_order(indices, candidate.grips)
                try:
                    probe.rehearse_next()
                except (Fault, ValueError):
                    continue
                self.apply_order(indices, candidate.grips)
                self.recovery.record(self, fault, "use a screened new order for the remaining placements")
                return True
        return False

    def rehearse_next(self):
        """Check the first revised placement against current dynamics in a private workcell."""
        self.visual_pose = self.visual_pickup = self.visual_check = self.visual_support = None
        self.visual_interface = None
        self.visual_plate_interface = self.visual_final_align = self.guide_contact = False
        self.slot_bricks = set()
        for _ in self.place(self.completed):
            pass

    def use_spare(self, fault):
        index = self.completed
        if index >= len(self.names) or self.robot.gripping or self.visual_recovery is None:
            return False
        body = self.sim.model.body(self.names[index]).id
        if self.links.connected(self.plate, body):
            return False
        # A retired brick must be clear of the plate, including the approach margin.
        if np.max(np.abs(self.sim.data.body(body).xpos[:2]-DEST)) < .05:
            return False
        for name in self.stock_names:
            if name in self.names:
                continue
            self.active = self.sim.model.body(name).id
            slot = self.stock_slot(name)
            try:
                check_supply(self)
                observation = yield from self.recapture_stock(slot)
            except Fault as exc:
                if exc.issue not in (Issue.SUPPLY, Issue.VISION):
                    raise
                continue
            # Prefer a real pickup rehearsal to treating a visible spare as reachable.
            probe = self.motion_probe()
            probe.substitute(name)
            try:
                probe.rehearse_next()
            except (Fault, ValueError):
                continue
            self.recovery.retry(self, Fault(Issue.GRASP, str(fault)), "pick a screened spare brick",
                                stage="spare stock")
            self.substitute(name)
            self.recovered_pickups[slot] = observation
            return True
        self.active = body
        return False

    def substitute(self, name):
        i = self.completed
        self.parts = self.parts - {self.sim.model.body(self.names[i]).id} | {self.sim.model.body(name).id}
        self.names = (*self.names[:i], name, *self.names[i+1:])

    def extract_top(self, observed, grip_name, lift_offset, jaw_limit=.09):
        """Regrip and lift the top brick using contact, then stage it for a re-pick."""
        self.completed -= 1
        index = self.completed
        self.select_part(index)
        self.rework_supports = {}
        for name in self.names[:index]:
            body = self.sim.data.body(name)
            self.rework_supports[body.id] = (body.xpos.copy(), body.xmat.reshape(3, 3).copy())
        grip = GRIPS[grip_name]
        _, _, _, yaw = self.instructions[index]
        roll = grip.target_roll(yaw)
        if self.adaptive_recovery:
            observed_yaw = np.rad2deg(np.arctan2(observed[1, 0], observed[0, 0]))
            roll += np.deg2rad((observed_yaw-yaw+90) % 180-90)
        centre = observed[:3, 3]
        xy = centre[:2]-grip.offset*grip.direction(roll)
        depth = PICK+centre[2]+lift_offset
        high = max(.158, depth+.008)
        goal = self.kin.vertical(np.r_[xy, high], self.robot.positions[:5], roll)
        self.phase = "rework approach"
        self.robot.start(approach(self, np.r_[goal, grip.opening], xy, roll))
        yield from self.advance()
        yield from self.recovery_line("rework descend", xy, depth, .012, allow_pick=True)
        self.phase = "rework close"
        self.sim.jaw_limit = jaw_limit
        self.robot.gripping = True
        yield from self.jaw(-.025)
        self.check_grip()
        # This is a short vertical pull. Only the existing breakable clutch can release the brick.
        yield from self.line("rework lift", xy, depth+.003, .004)
        self.check_grip()
        if self.links.connected(self.plate, self.active):
            raise Fault(Issue.CONNECTION, "The bounded lift did not detach the top brick")
        if index and inspect(self, index).reason:
            raise Fault(Issue.DISTURBED, "Support moved during top-brick removal")
        if self.adaptive_recovery:
            slot = self.stock_slot(self.names[index])
            self.pickup_return = np.asarray(self.supply[slot])-grip.offset*grip.direction(roll)
        yield from self.stage_carried(grip)
        if index and inspect(self, index).reason:
            raise Fault(Issue.DISTURBED, "Support moved while staging the top brick")
        self.rework_supports.clear()

    def repair_last_placement(self, fault):
        """Only attempt removal for a single exposed top brick with a verified prefix."""
        if (not self.rework_top or self.reworked_top or self.robot.gripping
                or self.visual_check is None or self.visual_support is None or self.visual_recovery is None
                or self.completed != len(self.names) or self.last_seat is None
                or self.phase != "stability" or self.result is None
                or not self.result.reason.startswith("Final pose error")):
            raise fault
        index = self.completed-1
        brick = Brick(*self.instructions[index])
        if (any(Brick(*row).layer > brick.layer for row in self.instructions[:index])
                or index and inspect(self, index).reason):
            raise Fault(Issue.DISTURBED, "Top rework requires a verified prefix") from fault
        yield from self.visual_check(self, self.completed)
        if index and inspect(self, index).reason:
            raise Fault(Issue.DISTURBED, "The prefix changed during the fresh RGB check") from fault
        observed = self.visual_support(brick)
        nominal = np.r_[DEST + [brick.x*PITCH, brick.y*PITCH], (brick.layer+1)*HEIGHT]
        if np.linalg.norm(observed[:3, 3]-nominal) > .001:
            raise Fault(Issue.VISION, "Top brick is outside the re-grasp region") from fault
        self.robot.stop()
        preferred = self.grips[index]
        alternative = "length" if preferred == "width" else "width"
        failures = []
        for grip, lift_offset, jaw_limit in ((preferred, 0., .09), (preferred, .0015, .09),
                                             (preferred, .0015, .06), (alternative, .0015, .09)):
            probe = self.motion_probe()
            try:
                for _ in probe.extract_top(observed, grip, lift_offset, jaw_limit):
                    pass
            except (Fault, ValueError) as exc:
                failures.append(f"{grip} during {probe.phase} ({exc})")
            else:
                break
        else:
            raise Fault(Issue.DISTURBED, f"Top brick left in place. Rework screen rejected "
                                         f"all approaches. {'; '.join(failures)}") from fault
        self.reworked_top = True
        self.recovery.retry(self, fault, f"remove only the top brick with the {grip} grip and stage it",
                            stage="top rework")
        yield from self.extract_top(observed, grip, lift_offset, jaw_limit)
        slot = self.stock_slot(self.names[index])
        self.recovered_pickups[slot] = yield from self.recapture_stock(slot)
        if index:
            yield from self.visual_check(self, index)

    def exposed_fault(self):
        count = self.completed
        if (self.pending_release == count and count < len(self.names)
                and self.links.connected(self.plate, self.sim.model.body(self.names[count]).id)):
            count += 1
        graph = dependencies(self.target)
        placed = tuple(Brick(*row) for row in self.instructions[:count])
        suspects = []
        for i, brick in enumerate(placed):
            part = self.sim.data.body(self.names[i])
            goal = brick.world_pose(np.eye(4))
            error = np.linalg.norm(part.xpos-goal[:3, 3]-[*DEST, HEIGHT])*1000
            rotation = goal[:3, :3].T @ part.xmat.reshape(3, 3)
            trace = rotation[2, 2]+abs(rotation[0, 0]+rotation[1, 1])
            angle = np.rad2deg(np.arccos(np.clip((trace-1)/2, -1, 1)))
            if error > self.tolerance.mm or angle > self.tolerance.degrees:
                suspects.append(i)
        if len(suspects) != 1 or any(placed[suspects[0]] in graph[other] for other in placed):
            return None
        index = suspects[0]
        order = tuple(i for i in range(count) if i != index) + (index,) + tuple(range(count, len(self.names)))
        return index, count, order

    def repair_exposed(self, fault):
        """Repair one exposed misplaced brick, including a placement earlier in the order."""
        candidate = self.exposed_fault()
        if candidate is None or self.robot.gripping or self.visual_repair is None:
            raise fault
        index, count, order = candidate
        part = self.sim.model.body(self.names[index]).id
        if not self.links.connected(self.plate, part):
            raise fault
        self.robot.stop()
        self.staging_exclusions = frozenset({part})
        try:
            yield from self.park_for_view()
        finally:
            self.staging_exclusions = frozenset()
        if self.links.connected(self.plate, part) and self.exposed_fault() is None:
            if self.pending_release is not None and (yield from self.finish_pending_release(fault)):
                return
            if self.completed and not inspect(self, self.completed).reason:
                if self.visual_check is not None:
                    yield from self.visual_check(self, self.completed)
                return
            raise fault
        try:
            observed = self.visual_repair(self, index)
        except Fault as exc:
            raise Fault(exc.issue, f"{fault.detail}. Re-grasp observation unavailable: {exc.detail}") from exc
        fixed, observed = yield from self.adjust_in_place(fault, observed, index, count)
        if fixed:
            return
        yield from self.screen_and_stage(fault, observed, index, count, order)

    def adjust_in_place(self, fault, observed, index, count):
        for attempt in range(2):
            if not (yield from self.level_exposed(fault, observed, index, count, attempt)):
                break
            if not inspect(self, count).reason:
                yield from self.verify_release(count-1)
                return True, observed
            observed = self.visual_repair(self, index)
        return False, observed

    @staticmethod
    def high_studs(pose):
        studs = np.column_stack((STUD_XY, np.full(len(STUD_XY), HEIGHT+STUD_HEIGHT)))
        world = studs @ pose[:3, :3].T + pose[:3, 3]
        order = np.argsort(-world[:, 2], kind="stable")
        return world[order[:2]], np.ptp(world[:, 2])

    def level_exposed(self, fault, observed, index, count, attempt):
        """Choose an exposed high edge from RGB and screen an unloaded fingertip press."""
        if count > 1 and index == count-1 and inspect(self, count-1).reason:
            return False
        if not .00018 <= self.high_studs(observed)[1] <= .0016:
            return False
        yield from self.advance(.05)
        before = inspect(self, count)
        if not before.reason:
            return True
        loose = self.pending_release == index and before.reason == "Disconnected replica"
        if not loose and not before.reason.startswith("Final pose error"):
            return False
        fresh = self.visual_repair(self, index)
        points, rise = self.high_studs(fresh)
        old_direction = observed[2, :2] @ observed[:2, :2].T
        new_direction = fresh[2, :2] @ fresh[:2, :2].T
        if (not .00018 <= rise <= .0016 or old_direction @ new_direction <= 0
                or np.linalg.norm(fresh[:3, 2]-observed[:3, 2]) > .012
                or np.linalg.norm(fresh[:3, 3]-observed[:3, 3]) > .0005):
            self.recovery.record(self, fault, "high side withheld because the RGB fits disagree")
            return False
        self.recovery.record(self, fault, f"screen an in-place press for the {rise*1000:.2f} mm RGB rise")
        failures = []
        for point in points:
            outward = point[:2]-fresh[:2, 3]
            yaws = (0., -np.pi/2, np.pi/2, np.pi)
            orientations = sorted(yaws, key=lambda value: -(yaw_matrix(np.rad2deg(value))[:2, 0] @ outward))
            for yaw in orientations[:3]:
                probe = self.motion_probe()
                try:
                    for _ in probe.press_high_side(index, count, point, yaw):
                        pass
                    after = inspect(probe, count)
                    if after.reason and (not after.reason.startswith("Final pose error")
                                         or after.degrees > before.degrees-.1 or after.mm > before.mm+.05):
                        raise Fault(Issue.ALIGN, f"press settled at {after.mm:.3f} mm, {after.degrees:.3f}°")
                except (Fault, ValueError) as exc:
                    failures.append(f"{probe.phase} ({probe.level_load:.2f} N at fingertip): {exc}")
                    continue
                self.recovery.retry(self, fault, f"press the RGB high side ({rise*1000:.2f} mm rise, "
                                    f"offset {outward[0]*1000:+.1f}/{outward[1]*1000:+.1f} mm in X/Y)",
                                    stage=f"high-side press {attempt+1}")
                yield from self.press_high_side(index, count, point, yaw)
                return True
        reasons = " | ".join(dict.fromkeys(failures))
        self.recovery.record(self, fault, f"high-side press withheld after screening ({reasons})")
        return False

    def press_high_side(self, index, count, point, yaw):
        wrist = point-yaw_matrix(np.rad2deg(yaw)) @ FIXED_TIP
        safe = max(.158, wrist[2]+.006)
        goal = self.kin.vertical(np.r_[wrist[:2], safe], self.robot.positions[:5], yaw)
        self.select_part(index)
        self.level_load = 0.
        self.level_backoff = STACK_LEVEL_BACKOFF_LOAD if self.instructions[index][2] else SEAT_BACKOFF_LOAD
        active = self.active
        self.level_welds = frozenset(edge for edge in self.links.held if active in self.links.pairs[edge])
        previous_exclusions = self.staging_exclusions
        self.staging_exclusions = previous_exclusions | {active}
        for finger in self.fingers:
            self.allowed[finger, active] = self.allowed[active, finger] = False
        try:
            self.phase = "level approach"
            self.robot.start(approach(self, np.r_[goal, .45], wrist[:2], yaw))
            yield from self.advance()
            yield from self.recovery_line("level approach", wrist[:2], wrist[2]+.0015, .018)
            if index == count-1 and count > 1 and inspect(self, count-1).reason:
                raise Fault(Issue.DISTURBED, "The supports did not verify at the press checkpoint")
            self.rework_supports = {
                body.id: (body.xpos.copy(), body.xmat.reshape(3, 3).copy())
                for i, name in enumerate(self.names[:count]) if i != index
                for body in (self.sim.data.body(name),)
            }
            # Only the fixed finger may touch the target during the press and retreat.
            fixed = self.sim.model.body("compliant_fingers" if self.compliant else "gripper").id
            self.allowed[fixed, active] = self.allowed[active, fixed] = True
            yield from self.line("level press", wrist[:2], wrist[2]-.00065, .003, guarded_seat=True)
            yield from self.line("level retract", wrist[:2], safe, .024)
            yield from self.advance(.12)
            if self.level_load < .05:
                raise Fault(Issue.CONNECTION, "Fingertip did not contact the selected side")
            if not self.links.connected(self.plate, active):
                raise Fault(Issue.CONNECTION, "High-side press did not leave the studs engaged")
        finally:
            self.staging_exclusions = previous_exclusions
            self.rework_supports = {}
            self.level_welds = frozenset()
            for finger in self.fingers:
                self.allowed[finger, active] = self.allowed[active, finger] = False

    def recover_loose_placement(self, fault):
        index = self.completed
        if self.pending_release != index or self.robot.gripping:
            raise fault
        self.select_part(index)
        if self.links.connected(self.plate, self.active):
            raise fault
        self.robot.stop()
        if self.last_seat is not None:
            probe = self.motion_probe()
            try:
                for _ in probe.reconnect_released():
                    pass
            except (Fault, ValueError):
                pass
            else:
                self.recovery.retry(self, fault, "repeat the screened press on the seated loose brick",
                                    stage="released press")
                yield from self.reconnect_released()
                yield from self.verify_release(index)
                return
        if self.visual_repair is None:
            raise fault
        if not (yield from self.park_for_view()):
            yield from self.retreat()
        observed = self.visual_repair(self, index)
        fixed, observed = yield from self.adjust_in_place(fault, observed, index, index+1)
        if fixed:
            return
        yield from self.screen_and_stage(fault, observed, index, index+1, tuple(range(len(self.names))))

    def reconnect_released(self):
        target, height, cleared, depth, side = self.last_seat
        part = self.sim.data.body(self.active)
        if (np.linalg.norm(part.xpos[:2]-target) > .00025
                or abs(part.xpos[2]-height) > .0003 or part.xmat[8] < .9998
                or np.linalg.norm(part.cvel) > .02):
            raise Fault(Issue.CONNECTION, "Loose brick is outside the safe press envelope")
        grip = GRIPS[self.grips[self.completed]]
        roll = grip.target_roll(self.instructions[self.completed][3])
        wrist = self.kin.vertical(np.r_[cleared, .158], self.robot.positions[:5], roll)
        path = approach(self, np.r_[wrist, self.release_gap], cleared, roll)
        self.phase = "return"
        self.robot.start(path)
        yield from self.advance()
        destination = cleared + .001*side
        yield from self.line("return", cleared, depth-.0004, .04)
        yield from self.line("seat", destination, depth-.0004, .006, guarded_seat=True)
        if not self.links.connected(self.plate, self.active):
            yield from self.retry_seat(part, target, height, destination, depth, counted=True)
        if not self.links.connected(self.plate, self.active):
            raise Fault(Issue.CONNECTION, "Repeat press did not reconnect the brick")
        yield from self.line("clear", cleared, depth-.0004, .012)
        yield from self.line("retract", cleared, .158)

    def screen_and_stage(self, fault, observed, index, count, order):
        preferred = self.grips[index]
        alternate = "length" if preferred == "width" else "width"
        failures = []
        for grip, lift, jaw in ((preferred, 0., .09), (preferred, .00075, TORQUE),
                                (preferred, .0015, .09), (preferred, .0023, .09),
                                (alternate, .00075, .09), (alternate, .0015, .09)):
            probe = self.motion_probe()
            probe.apply_order(order)
            probe.completed = count
            if count > 1 and inspect(probe, count-1).reason:
                raise Fault(Issue.DISTURBED, "The remaining placements cannot be preserved") from fault
            try:
                for _ in probe.extract_top(observed, grip, lift, jaw):
                    pass
            except (Fault, ValueError) as exc:
                failures.append(f"{grip} during {probe.phase}: {exc}")
                continue
            break
        else:
            raise Fault(Issue.DISTURBED, f"{fault.detail}. Exposed brick left in place. "
                                         + " | ".join(failures)) from fault
        self.recovery.retry(self, fault, "stage only the exposed misplaced brick", stage="exposed repair")
        self.apply_order(order)
        self.completed = count
        self.pending_release = count-1
        yield from self.extract_top(observed, grip, lift, jaw)
        self.pending_release = None
        slot = self.stock_slot(self.names[self.completed])
        if self.visual_recovery is not None:
            self.recovered_pickups[slot] = yield from self.recapture_stock(slot)
            self.try_alternate_grip(fault, self.recovered_pickups[slot], require_final_pose=True)
        if self.completed and self.visual_check is not None:
            yield from self.visual_check(self, self.completed)

    def retreat(self, *, verify_prefix=True):
        """Check an upward escape against the measured scene before moving."""
        xy = self.sim.data.ctrl.copy()
        origin = self.kin.forward(xy[:5], np.eye(4))[:3, 3]
        if origin[2] < .157:
            path = straight(self.kin, xy, np.r_[origin[:2], .158], self.robot.dt, .045)
            if not clear(self, path):
                if not (self.adaptive_recovery and (yield from self.park_for_view())):
                    raise Fault(Issue.COLLISION, "Upward retreat obstructed")
            else:
                self.phase = "retreat"
                self.robot.start(path)
                yield from self.advance()
        if self.completed and verify_prefix:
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
        phases = ("approach", "descend", "retreat", "camera clearance") if self.adaptive_recovery else ("descend",)
        if self.phase not in phases or self.robot.gripping:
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
        if self.completed and self.visual_check is not None:
            yield from self.visual_check(self, self.completed)

    def fallen(self):
        return [i for i in range(self.completed)
                if not self.links.connected(self.plate, self.sim.model.body(self.names[i]).id)]

    def rebuild(self, fault):
        """Preserve verified survivors and reconstruct the missing subsequence."""
        if self.robot.gripping or self.phase not in ("approach", "descend", "stability", "retract"):
            raise fault
        if fault.issue == Issue.VISION:
            fault = Fault(Issue.DISTURBED, "A brick detached during RGB verification")
        if (self.phase == "stability" and self.last_seat is not None
                and self.fallen() == [self.completed-1]):
            target, height, cleared, depth, side = self.last_seat
            part = self.sim.data.body(self.names[-1])
            if (np.linalg.norm(part.xpos[:2]-target) <= .00025
                    and abs(part.xpos[2]-height) <= .0003 and part.xmat[8] >= .9998
                    and np.linalg.norm(part.cvel) <= .02):
                # A loose top brick can remain seated on the studs. Reverse the
                # just-completed withdrawal instead of treating it as table stock.
                if self.visual_check is not None:
                    yield from self.visual_check(self, self.completed)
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
        self.pending_release = None
        if kept:
            self.verify(len(kept))
        for name in self.names[len(kept):len(kept)+len(missing)]:
            self.active = self.sim.model.body(name).id
            check_supply(self)
            if self.visual_pickup is not None:
                if self.visual_recovery is None:
                    raise Fault(Issue.VISION, "Detached stock has no RGB recovery source")
                slot = self.stock_slot(name)
                self.recovered_pickups[slot] = yield from self.recapture_stock(slot)
        yield from self.retreat()
        if kept and self.visual_check is not None:
            yield from self.visual_check(self, len(kept))

    def recover_fault(self, fault):
        if fault.issue in (Issue.GRASP, Issue.DROP):
            yield from self.recover_pick(fault)
        elif fault.issue in (Issue.DISTURBED, Issue.VISION) and self.fallen():
            yield from self.rebuild(fault)
        elif fault.issue == Issue.DISTURBED and self.phase == "stability" and self.rework_top:
            yield from self.repair_last_placement(fault)
        elif (fault.issue in (Issue.ALIGN, Issue.VISION, Issue.CONNECTION, Issue.COLLISION, Issue.MOTION)
              and self.visual_recovery is not None and self.robot.gripping):
            yield from self.recover_carried(fault)
        elif fault.issue in (Issue.COLLISION, Issue.DISTURBED, Issue.MOTION):
            yield from self.recover_empty(fault)
        else:
            raise fault

    def finish_pending_release(self, fault):
        index = self.pending_release
        if index != self.completed or self.robot.gripping:
            return False
        self.select_part(index)
        if not self.links.connected(self.plate, self.active):
            return False
        self.robot.stop()
        mujoco.mj_forward(self.sim.model, self.sim.data)
        if self.unexpected():
            raise fault
        self.recovery.retry(self, Fault(Issue.CONNECTION, str(fault)),
                            "retreat and verify the connected brick in place", stage="released verification")
        yield from self.retreat(verify_prefix=False)
        self.phase = "retract"
        yield from self.verify_release(index)
        return True

    def restore_unheld_stock(self, fault, *, replan=False):
        """Recover from a second failure after staging or a missed stock observation."""
        if self.robot.gripping or self.completed >= len(self.names):
            return False
        self.select_part(self.completed)
        if self.links.connected(self.plate, self.active):
            return False
        self.robot.stop()
        mujoco.mj_forward(self.sim.model, self.sim.data)
        if self.unexpected():
            return False
        try:
            check_supply(self)
        except Fault as exc:
            if exc.issue != Issue.SUPPLY:
                raise
            self.phase = "stock settling"
            yield from self.advance(.25)
            try:
                check_supply(self)
            except Fault:
                if (yield from self.use_spare(fault)):
                    return True
                return self.replan_remaining(fault)
        self.recovery.retry(self, Fault(Issue.GRASP, str(fault)), "check stock again from a clear view",
                            stage="fresh stock view")
        yield from self.retreat()
        if self.completed and self.visual_check is not None:
            yield from self.visual_check(self, self.completed)
        slot = self.stock_slot(self.names[self.completed])
        if self.visual_recovery is not None:
            self.recovered_pickups[slot] = yield from self.recapture_stock(slot)
        if replan or fault.issue == Issue.MOTION:
            return self.replan_remaining(fault)
        return True

    def stage_during_disturbance(self, fault, affected):
        self.staging_exclusions = frozenset(self.sim.model.body(self.names[i]).id for i in affected)
        try:
            # Collision checks remain active, including against the affected bricks.
            yield from self.recover_carried(Fault(Issue.ALIGN, str(fault)))
        finally:
            self.staging_exclusions = frozenset()
        self.phase = "retract"

    def recover_adaptively(self, fault):
        if isinstance(fault, RetryLimit):
            if self.robot.gripping and fault.issue in (Issue.ALIGN, Issue.CONNECTION, Issue.COLLISION):
                yield from self.recover_carried(Fault(fault.issue, str(fault)))
                return
            raise fault
        if fault.issue == Issue.TIMEOUT:
            raise fault
        if fault.issue == Issue.VISION and self.completed == len(self.names) and not self.fallen():
            self.recovery.retry(self, Fault(Issue.ALIGN, str(fault)), "park and repeat final RGB verification",
                                stage="final survey")
            self.robot.stop()
            yield from self.park_for_view()
            return
        if fault.issue in (Issue.VISION, Issue.COLLISION, Issue.MOTION):
            try:
                if (yield from self.finish_pending_release(fault)):
                    return
            except Fault as exc:
                if (exc.issue != Issue.VISION or self.exposed_fault() is None
                        or self.robot.gripping or self.visual_repair is None):
                    raise
                yield from self.repair_exposed(exc)
                return
        if fault.issue == Issue.CONNECTION and self.pending_release == self.completed and not self.robot.gripping:
            yield from self.recover_loose_placement(fault)
            return
        if fault.issue == Issue.DISTURBED and self.robot.gripping:
            missing = self.fallen()
            candidate = self.exposed_fault()
            if missing:
                yield from self.stage_during_disturbance(fault, missing)
                yield from self.rebuild(fault)
                return
            if candidate is not None:
                yield from self.stage_during_disturbance(fault, [candidate[0]])
                yield from self.repair_exposed(fault)
                return
        if fault.issue == Issue.DISTURBED and not self.fallen() and not self.robot.gripping:
            if self.exposed_fault() is not None and self.visual_repair is not None:
                yield from self.repair_exposed(fault)
                return
        if (not self.robot.gripping and self.phase == "approach"
                and fault.issue in (Issue.MOTION, Issue.COLLISION)):
            if (yield from self.restore_unheld_stock(fault, replan=True)):
                return
        try:
            yield from self.recover_fault(fault)
        except Fault as secondary:
            if (isinstance(secondary, RetryLimit)
                    or secondary.issue not in (Issue.VISION, Issue.SUPPLY, Issue.GRASP, Issue.DROP, Issue.MOTION)):
                raise
            if not (yield from self.restore_unheld_stock(secondary)):
                raise

    def operator_restock(self):
        """Apply one explicit simulated operator intervention from the paused workcell."""
        if not self.sim.paused or self.robot.gripping or self.recovery.checkpoint is None:
            return False
        candidate = self.exposed_fault()
        index = self.completed if candidate is None else candidate[0]
        if index >= len(self.names):
            return False
        name = self.names[index]
        body = self.sim.model.body(name).id
        connected = self.links.connected(self.plate, body)
        if connected and candidate is None:
            return False
        if any(body in pair and pair & self.fingers for pair, _ in self.contacts()):
            return False
        probe = self.motion_probe()
        probe.active = body
        slot = self.stock_slot(name)
        joint = probe.sim.data.joint(name)
        joint.qpos[:] = [*self.supply[slot], .0001, np.sqrt(.5), 0, 0, np.sqrt(.5)]
        joint.qvel[:] = 0.
        removed_edges = [edge for edge in self.links.held if body in self.links.pairs[edge]]
        for edge in removed_edges:
            probe.sim.data.eq_active[edge] = False
            del probe.links.held[edge]
        if candidate is not None:
            _, count, order = candidate
            probe.apply_order(order)
            probe.completed = count-1
        mujoco.mj_forward(probe.sim.model, probe.sim.data)
        try:
            check_supply(probe)
            if (probe.completed and inspect(probe, probe.completed).reason
                    or any(body in pair and not pair <= probe.bench for pair, _ in probe.contacts())):
                return False
        except Fault:
            return False
        live_joint = self.sim.data.joint(name)
        live_joint.qpos[:] = joint.qpos
        live_joint.qvel[:] = 0.
        for edge in removed_edges:
            self.sim.data.eq_active[edge] = False
            del self.links.held[edge]
            self.links.timer[edge] = 0.
        if candidate is not None:
            self.apply_order(order)
            self.completed = count-1
        if connected or self.pending_release == index:
            self.operator_reworked = name
        self.pending_release = None
        self.active = body
        self.recovered_pickups.pop(slot, None)
        mujoco.mj_forward(self.sim.model, self.sim.data)
        self.recovery.record(self, Fault(Issue.SUPPLY, name), "operator moved the brick to stock")
        return True

    def pause_and_recheck(self, fault):
        while fault.issue not in (Issue.OVERLOAD, Issue.INVALID, Issue.CANCEL):
            prefix = self.completed
            while prefix and inspect(self, prefix).reason:
                prefix -= 1
            jaw = self.sim.data.ctrl[5]
            self.robot.stop()
            if self.robot.gripping:
                self.sim.data.ctrl[5] = jaw
            self.sim.paused = True
            self.recovery.pause(self, fault, prefix)
            previous_stock = [self.sim.data.joint(name).qpos.copy() for name in self.stock_names]
            if self.recovery_prompt is None or not self.recovery_prompt(fault):
                raise fault
            mujoco.mj_forward(self.sim.model, self.sim.data)
            if self.unexpected():
                fault = Fault(Issue.COLLISION, "Contact still blocks recovery")
                continue
            self.deadline = self.sim.data.time + 60.
            exhausted = isinstance(fault, RetryLimit) or fault.issue == Issue.TIMEOUT
            stock_changed = any(np.linalg.norm(self.sim.data.joint(name).qpos[:3]-pose[:3]) > .0001
                                or abs(self.sim.data.joint(name).qpos[3:] @ pose[3:]) < .99999
                                for name, pose in zip(self.stock_names, previous_stock, strict=True))
            old_baseline = self.recovery.retry_baseline
            self.recovery.retry_baseline = self.recovery.attempts.copy()
            self.sim.paused = False
            try:
                if self.robot.gripping:
                    yield from self.recover_carried(Fault(Issue.ALIGN, str(fault)))
                    if self.completed and self.visual_check is not None:
                        yield from self.visual_check(self, self.completed)
                elif (yield from self.finish_pending_release(fault)):
                    pass
                else:
                    if self.completed and inspect(self, self.completed).reason:
                        raise Fault(Issue.DISTURBED, "The placed prefix still needs repair")
                    yield from self.retreat()
                    # A manual edit can occur at the previous camera timestamp.
                    yield from self.advance(.05)
                    if self.completed and self.visual_check is not None:
                        yield from self.visual_check(self, self.completed)
                    if self.completed < len(self.names):
                        self.select_part(self.completed)
                        check_supply(self)
                        if self.visual_recovery is not None:
                            slot = self.stock_slot(self.names[self.completed])
                            self.recovered_pickups[slot] = yield from self.recapture_stock(slot)
                            if self.operator_reworked == self.names[self.completed]:
                                self.try_alternate_grip(fault, self.recovered_pickups[slot], require_final_pose=True)
                                self.operator_reworked = None
                        if exhausted and not stock_changed:
                            changed = self.visual_recovery is not None and self.try_alternate_grip(
                                fault, self.recovered_pickups[self.stock_slot(self.names[self.completed])])
                            if not changed and not self.replan_remaining(fault):
                                raise fault
            except (Fault, ValueError) as exc:
                self.recovery.retry_baseline = old_baseline
                fault = exc if isinstance(exc, Fault) else Fault(Issue.MOTION, str(exc))
                continue
            self.recovery.record(self, fault, "resume from fresh verified evidence")
            return
        raise fault

    def run(self):
        if self.recovery.terminal:
            raise RuntimeError("Reset required after a terminal failure")
        try:
            self.deadline = self.sim.data.time + 60.
            while True:
                try:
                    if self.completed == len(self.instructions):
                        if self.visual_seating is not None:
                            self.phase = "stability"
                            yield from self.verify_from_rgb(self.completed)
                        else:
                            yield from confirm(self)
                            if self.visual_check is not None:
                                yield from self.visual_check(self, self.completed)
                        yield from self.return_home()
                        break
                    yield from self.place(self.completed)
                    self.deadline = self.sim.data.time + 60.
                except (Fault, ValueError) as exc:
                    fault = exc if isinstance(exc, Fault) else Fault(Issue.MOTION, str(exc))
                    if self.visual_seating is not None:
                        if fault.issue not in (Issue.OVERLOAD, Issue.INVALID, Issue.CANCEL):
                            self.recovery.pause(self, fault, self.completed)
                        raise fault
                    if not self.adaptive_recovery:
                        if fault is not exc:
                            raise fault from exc
                        yield from self.recover_fault(fault)
                        continue
                    try:
                        yield from self.recover_adaptively(fault)
                    except (Fault, ValueError) as secondary:
                        reason = secondary if isinstance(secondary, Fault) else Fault(Issue.MOTION, str(secondary))
                        yield from self.pause_and_recheck(reason)
            self.phase = "verified"
        except (RuntimeError, ValueError) as exc:
            fault = exc if isinstance(exc, Fault) else Fault(Issue.MOTION, str(exc))
            self.recovery.halt(self, fault)
            if exc is fault:
                raise
            raise fault from exc
