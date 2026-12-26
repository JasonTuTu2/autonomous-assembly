"""Kinematic screening in private MuJoCo data. Never write to the running robot."""
from dataclasses import dataclass

import mujoco
import numpy as np

from robotics.assembly import DEST, PICK, SUPPLY, scene
from planning.structure import PLATE_HALF
from robotics.grasp import GRIPS
from robotics.kinematics import Kinematics
from simulation.brick import HEIGHT, PITCH


@dataclass
class Candidate:
    grips: tuple
    end: np.ndarray
    score: float


class AccessCheck:
    def __init__(self, count, supply=SUPPLY):
        self.supply = supply
        if count > len(supply):
            raise ValueError(f"Robot has {len(SUPPLY)} supply bricks. Use 5 for a structural plan.")
        self.model = scene([f"part{i}" for i in range(count)], supply)
        self.data = mujoco.MjData(self.model)
        self.kin = Kinematics(self.model)
        self.routes = {(): [Candidate((), np.zeros(6), 0.)]}
        self.fingers = {self.model.body(n).id for n in ("gripper", "moving_jaw_so101_v1")}
        self.plate = self.model.body("plate").id
        self.arm = set(self.model.jnt_bodyid[:6])

    @staticmethod
    def priority(brick, locations):
        # A width release shifts slightly toward the fixed finger. Start on
        # the outside of a tight row so that drift opens the next gap.
        grip = GRIPS["width"]
        dx, dy = grip.direction(grip.target_roll(brick.yaw))
        return (brick.x + 2*dx, brick.y + 2*dy, brick.layer, brick.yaw) not in locations

    def selected(self, prefix):
        return self.routes[prefix][0].grips

    def __call__(self, prefix):
        if not prefix[-1].fits(PLATE_HALF):
            return "Outside the central 8x8 studs"
        choices, errors = [], []
        for name in GRIPS:
            # Retain both wrist end poses. If the best previous route blocks
            # the next approach, try the other before rejecting this order.
            for previous in self.routes[prefix[:-1]]:
                try:
                    candidate = self.screen(prefix, name, previous)
                except ValueError as exc:
                    errors.append(f"{name}: {exc}")
                else:
                    choices.append(candidate)
                    break
        if not choices:
            return f"Placement {len(prefix)} at {prefix[-1]}: " + ", ".join(errors)
        self.routes[prefix] = sorted(choices, key=lambda c: c.score, reverse=True)
        return None

    def screen(self, prefix, name, previous, *, pickup_yaw=90.):
        grip = GRIPS[name]
        b = prefix[-1]
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        i = len(prefix)-1
        active = m.body(f"part{i}").id
        supports = {self.plate} if b.layer == 0 else set()
        for j, placed in enumerate(prefix[:-1]):
            q = d.joint(f"part{j}").qpos
            q[:3] = [*(DEST + np.array([placed.x, placed.y])*PITCH), (placed.layer+1)*HEIGHT]
            angle = np.deg2rad(placed.yaw)/2
            q[3:] = [np.cos(angle), 0, 0, np.sin(angle)]
            if placed.layer == b.layer-1 and b.footprint & placed.footprint:
                supports.add(m.body(f"part{j}").id)
        q = previous.end.copy()
        # Only score clearance to existing bricks. Table, plate and active
        # brick contacts have their own stage-dependent collision checks.
        placed_ids = [m.body(f"part{j}").id for j in range(i)]
        collision = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        jaws = np.flatnonzero(collision & np.isin(m.geom_bodyid, list(self.fingers)))
        neighbours = np.flatnonzero(collision & np.isin(m.geom_bodyid, placed_ids))
        margin = .001
        part = d.joint(f"part{i}").qpos
        brick_yaw = np.deg2rad(pickup_yaw)
        pickup = brick_yaw % np.pi - np.pi/2 + grip.pickup_roll
        if pickup > np.pi/2:
            pickup -= np.pi
        part[3:] = [np.cos(brick_yaw/2), 0., 0., np.sin(brick_yaw/2)]
        source = np.array(self.supply[i]) - grip.offset*np.array([np.cos(pickup), np.sin(pickup)])
        yaw = grip.target_roll(b.yaw)
        side = grip.direction(yaw)
        dest = DEST + np.array([b.x, b.y])*PITCH - grip.offset*side
        # Account for measured slip during transport in the nominal seated grasp.
        carry_height = PICK + grip.slip
        carry_offset = grip.carry_offset
        z = carry_height + (b.layer+1)*HEIGHT

        def sample(stage, angles, carried=False):
            nonlocal margin
            d.qpos[:6] = angles
            if carried:
                pose = self.kin.forward(angles[:5], np.eye(4))
                seated = stage in ("insertion", "align")
                offset, height = (carry_offset, carry_height) if seated else (grip.offset, PICK)
                part[:3] = pose[:3, 3] + pose[:3, :3] @ [offset, 0, -height]
                theta = (np.arctan2(pose[1, 0], pose[0, 0])+brick_yaw-pickup)/2
                part[3:] = [np.cos(theta), 0, 0, np.sin(theta)]
            mujoco.mj_fwdPosition(m, d)
            if stage in ("insertion", "release", "clear") and neighbours.size:
                for jaw in jaws:
                    delta = d.geom_xpos[neighbours] - d.geom_xpos[jaw]
                    limit = m.geom_rbound[neighbours] + m.geom_rbound[jaw] + margin
                    for other in neighbours[np.linalg.norm(delta, axis=1) <= limit]:
                        margin = min(margin, mujoco.mj_geomDistance(m, d, jaw, other, margin, None))
            for a, c in m.geom_bodyid[d.contact.geom]:
                pair = {a, c}
                if self.arm & pair:
                    if active in pair and self.fingers & pair:
                        continue
                elif carried and active in pair:
                    if stage == "lift" and 0 in pair:
                        continue
                    if stage == "insertion" and pair & supports:
                        continue
                else:
                    continue
                raise ValueError(f"{stage} collision between "
                                 f"{m.body(a).name or 'table'} and {m.body(c).name or 'table'}")

        def sweep(stage, goal, carried=False):
            nonlocal q
            steps = max(1, int(np.ceil(np.max(abs(q-goal))/.04)))
            for angles in np.linspace(q, goal, steps+1)[1:]:
                sample(stage, angles, carried)
            q = goal

        def line(stage, xyz, carried, yaw=0., end_yaw=None):
            origin = self.kin.forward(q[:5], np.eye(4))[:3, 3]
            steps = max(1, int(np.ceil(np.linalg.norm(xyz-origin)/.01)))
            for j, point in enumerate(np.linspace(origin, xyz, steps+1)[1:], 1):
                angle = yaw if end_yaw is None else yaw + (end_yaw-yaw)*j/steps
                joint = self.kin.vertical(point, q[:5], angle)
                sweep(stage, np.r_[joint, q[5]], carried)

        sweep("approach", np.r_[self.kin.vertical(np.r_[source, .158], q[:5], pickup), grip.opening])
        line("pickup", np.r_[source, PICK], False, pickup)
        sweep("grasp", np.r_[q[:5], grip.closed])
        line("lift", np.r_[source, .158], True, pickup)
        line("transfer", np.r_[dest, .158], True, pickup, yaw if name == "length" else None)
        if yaw != pickup and name == "width":
            roll = q.copy()
            roll[4] += yaw-pickup
            if not self.kin.bounds[0,4] <= roll[4] <= self.kin.bounds[1,4]:
                raise ValueError("Wrist roll limit")
            sweep("rotation", roll, True)
        dest += (grip.offset-carry_offset)*side
        line("align", np.r_[dest, z+.005], True, yaw)
        line("insertion", np.r_[dest, z], True, yaw)
        crossed = b.layer and not any(
            prior.layer == b.layer-1 and prior.yaw == b.yaw and prior.footprint & b.footprint
            for prior in prefix[:-1])
        sweep("release", np.r_[q[:5], .06 if crossed and name == "width" else grip.release])
        line("clear", np.r_[dest-.001*side, z], False, yaw)
        line("retraction", np.r_[dest-.001*side, .158], False, yaw)
        # Prefer the better-proven width grip for close calls (0.5 mm).
        score = previous.score + margin - (.0005 if name == "length" else 0.)
        return Candidate(previous.grips+(name,), q, score)
