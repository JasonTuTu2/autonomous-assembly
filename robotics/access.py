"""Kinematic screening in private MuJoCo data. Never write to the running robot."""
import mujoco
import numpy as np

from robotics.assembly import DEST, OFFSET, OPEN, PICK, SUPPLY, scene
from robotics.kinematics import Kinematics
from simulation.brick import HEIGHT, PITCH


class AccessCheck:
    def __init__(self, count, supply=SUPPLY):
        self.supply = supply
        if count > len(supply):
            raise ValueError(f"Robot has {len(SUPPLY)} supply bricks. Use 5 for a structural plan.")
        self.model = scene([f"part{i}" for i in range(count)], supply)
        self.data = mujoco.MjData(self.model)
        self.kin = Kinematics(self.model)
        self.ends = {(): np.zeros(6)}
        self.fingers = {self.model.body(n).id for n in ("gripper", "moving_jaw_so101_v1")}
        self.plate = self.model.body("plate").id
        self.arm = set(self.model.jnt_bodyid[:6])

    def __call__(self, prefix):
        b = prefix[-1]
        if not b.fits(4):
            return "Outside the central 8x8 studs"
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
        q = self.ends[prefix[:-1]].copy()
        part = d.joint(f"part{i}").qpos
        source = np.array(self.supply[i]) - [OFFSET, 0]
        side = np.array([1., 0]) if b.yaw else np.array([0., -1])
        dest = DEST + np.array([b.x, b.y])*PITCH - OFFSET*side
        # Account for measured slip during transport in the nominal seated grasp.
        carry_height = PICK + .0015
        carry_offset = .002
        z = carry_height + (b.layer+1)*HEIGHT

        def sample(stage, angles, carried=False):
            d.qpos[:6] = angles
            if carried:
                pose = self.kin.forward(angles[:5], np.eye(4))
                seated = stage in ("insertion", "align")
                offset, height = (carry_offset, carry_height) if seated else (OFFSET, PICK)
                part[:3] = pose[:3, 3] + pose[:3, :3] @ [offset, 0, -height]
                theta = (np.arctan2(pose[1, 0], pose[0, 0])+np.pi/2)/2
                part[3:] = [np.cos(theta), 0, 0, np.sin(theta)]
            mujoco.mj_fwdPosition(m, d)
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

        def line(stage, xyz, carried, yaw=0.):
            origin = self.kin.forward(q[:5], np.eye(4))[:3, 3]
            steps = max(1, int(np.ceil(np.linalg.norm(xyz-origin)/.01)))
            for point in np.linspace(origin, xyz, steps+1)[1:]:
                joint = self.kin.vertical(point, q[:5], yaw)
                sweep(stage, np.r_[joint, q[5]], carried)

        try:
            sweep("approach", np.r_[self.kin.vertical(np.r_[source, .158], q[:5]), OPEN])
            line("pickup", np.r_[source, PICK], False)
            sweep("grasp", np.r_[q[:5], .035])
            line("lift", np.r_[source, .158], True)
            line("transfer", np.r_[dest, .158], True)
            yaw = 0. if b.yaw else -np.pi/2
            if yaw:
                roll = q.copy()
                roll[4] += yaw
                if roll[4] < self.kin.bounds[0, 4]:
                    raise ValueError("Wrist roll limit")
                sweep("rotation", roll, True)
            dest += (OFFSET-carry_offset)*side
            line("align", np.r_[dest, z+.005], True, yaw)
            line("insertion", np.r_[dest, z], True, yaw)
            crossed = b.layer and not any(
                prior.layer == b.layer-1 and prior.yaw == b.yaw and prior.footprint & b.footprint
                for prior in prefix[:-1])
            sweep("release", np.r_[q[:5], .06 if crossed else .09])
            line("clear", np.r_[dest-.001*side, z], False, yaw)
            line("retraction", np.r_[dest-.001*side, .158], False, yaw)
        except ValueError as exc:
            return f"Placement {i+1} at {b}: {exc}"
        self.ends[prefix] = q
        return None
