"""Conditional, breakable brick joints. Each live scene owns its model."""
from dataclasses import dataclass
from itertools import combinations
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from simulation.brick import HEIGHT, STUD_XY


@dataclass(frozen=True)
class Clutch:
    alignment: float = .00025
    angle: float = np.deg2rad(1.)
    seating: float = .0001
    press: float = .08
    dwell: float = .008
    pull_per_stud: float = .035
    moment_per_stud: float = .0005
    overload_time: float = .003


def add_welds(root, names):
    equality = ET.SubElement(root, "equality")
    for a, b in combinations(names, 2):
        ET.SubElement(equality, "weld", name=f"join_{a}_{b}", body1=a, body2=b,
                      active="false", torquescale=".016", solref=".003 1",
                      solimp=".95 .99 .0001")


def overlap(relative, rotation, settings, studs=STUD_XY):
    """Count matching stud centres in the lower brick's local frame."""
    if abs(relative[2] - HEIGHT) > settings.seating:
        return 0
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    quarter = np.pi/2
    if (rotation[2, 2] < np.cos(settings.angle)
            or abs(yaw - round(yaw/quarter)*quarter) > settings.angle):
        return 0
    sockets = STUD_XY @ rotation[:2, :2].T + relative[:2]
    distances = np.linalg.norm(sockets[:, None] - studs, axis=2)
    return int(np.count_nonzero(distances.min(axis=1) <= settings.alignment))


class Connections:
    def __init__(self, model, names, settings=Clutch(), plates=None):
        self.model = model
        self.settings = settings
        self.plates = plates or {}
        self.pairs = {model.equality(f"join_{a}_{b}").id:
                      (model.body(a).id, model.body(b).id)
                      for a, b in combinations(names, 2)}
        self.held = {}
        self.pressure = {}
        self.timer = dict.fromkeys(self.pairs, 0.)

    def connected(self, a, b):
        # A spanning forest avoids redundant welds around a loop.
        group = {a}
        for _ in self.held:
            for edge in self.held:
                pair = self.pairs[edge]
                if group.intersection(pair):
                    group.update(pair)
        return b in group

    def update(self, data, *, rocking=None):
        """Call immediately after each mj_step, before recomputing contacts."""
        m, cfg = self.model, self.settings
        force = np.empty(6)
        self.pressure = pressure = {}
        bodies = m.geom_bodyid[data.contact.geom]
        for i in np.flatnonzero((bodies[:, 0] != 0) & (bodies[:, 1] != 0)):
            a, b = bodies[i]
            contact = data.contact[i]
            up = data.xmat[a].reshape(3, 3)[:, 2]
            if abs(contact.frame[:3] @ up) < .95:
                continue
            mujoco.mj_contactForce(m, data, i, force)
            pair = frozenset((a, b))
            pressure[pair] = pressure.get(pair, 0.) + force[0]

        for edge, (a, b) in self.pairs.items():
            if edge in self.held and not data.eq_active[edge]:
                del self.held[edge]
                self.timer[edge] = 0.
                continue
            if not pressure and edge not in self.held:
                self.timer[edge] = 0.
                continue
            ra, rb = (data.xmat[i].reshape(3, 3) for i in (a, b))
            delta = data.xpos[b] - data.xpos[a]
            above = delta @ ra[:, 2] > 0
            if edge in self.held:
                # Weld rows are three translation and three rotation multipliers.
                mask = ((data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                        & (data.efc_id == edge))
                load = data.efc_force[mask]
                if len(load) != 6:
                    continue
                count = self.held[edge]
                pull = load[:3] @ ra[:, 2] * (1 if above else -1)
                moment = np.linalg.norm(load[3:]) * m.eq_data[edge, 10] / 2
                if rocking is not None and edge in rocking[0]:
                    # A top-side press can rock a partly seated connection. The
                    # fingertip moment can be carried by contacts around the weld.
                    moment = max(moment, rocking[1])
                overloaded = pull > count*cfg.pull_per_stud or moment > count*cfg.moment_per_stud
                self.timer[edge] = self.timer[edge]+m.opt.timestep if overloaded else 0.
                if self.timer[edge] >= cfg.overload_time:
                    data.eq_active[edge] = False
                    del self.held[edge]
                    self.timer[edge] = 0.
                continue

            pressed = pressure.get(frozenset((a, b)), 0.) >= cfg.press
            if not pressed or self.connected(a, b):
                self.timer[edge] = 0.
                continue
            count = (overlap(ra.T @ delta, ra.T @ rb, cfg, self.plates.get(a, STUD_XY))
                     if above else overlap(-rb.T @ delta, rb.T @ ra, cfg,
                                           self.plates.get(b, STUD_XY)))
            if not count:
                self.timer[edge] = 0.
                continue
            self.timer[edge] += m.opt.timestep
            if self.timer[edge] >= cfg.dwell:
                # Record actual relative position and orientation, never snap.
                m.eq_data[edge, 3:6] = ra.T @ delta
                mujoco.mju_mat2Quat(m.eq_data[edge, 6:10], (ra.T @ rb).ravel())
                data.eq_active[edge] = True
                self.held[edge] = count
                self.timer[edge] = 0.
