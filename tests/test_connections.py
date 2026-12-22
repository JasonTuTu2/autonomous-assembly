import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from simulation.brick import HEIGHT, add_brick
from simulation.brick_lab import Bench
from simulation.connections import Connections, add_welds


def advance(bench, seconds, upper=0., lower=0.):
    for _ in range(round(seconds/bench.model.opt.timestep)):
        bench.step(upper, lower)


@pytest.mark.parametrize("offset,yaw,count", [
    (0., 0., 8), (.008, 0., 6), (0., np.pi/2, 4), (.003, 0., 0),
])
def test_press(offset, yaw, count):
    b = Bench(offset, yaw)
    advance(b, .12)
    assert not b.connections.held
    advance(b, .05, -.18)
    assert sum(b.connections.held.values()) == count
    assert b.data.eq_active[0] == bool(count)
    b.reset()
    assert not b.connections.held and not b.data.eq_active[0]


@pytest.mark.parametrize("dt", [.00025, .0005, .001])
def test_lift_and_break(dt):
    b = Bench(timestep=dt)
    advance(b, .1)
    advance(b, .04, -.18)
    advance(b, .05, .06)
    assert b.data.qpos[2] > .003
    assert b.data.qpos[9]-b.data.qpos[2] == pytest.approx(HEIGHT, abs=.00005)
    advance(b, .1)
    advance(b, .01, .5, -.6)
    assert not b.data.eq_active[0]
    assert b.data.qpos[9]-b.data.qpos[2] > HEIGHT+.001


def test_brief_contact_and_no_snap():
    b = Bench(.00012)
    advance(b, .12)
    advance(b, .002, -.18)
    assert not b.data.eq_active[0]
    advance(b, .04, -.18)
    assert b.data.eq_active[0]
    assert b.data.qpos[7]-b.data.qpos[0] == pytest.approx(.00012, abs=1e-5)


def test_bridge():
    root = ET.fromstring('<mujoco><option timestep=".0005"/><worldbody>'
                         '<geom type="plane" size=".2 .2 .01"/></worldbody></mujoco>')
    world = root.find("worldbody")
    add_brick(world, "left", (-.016, 0, .00001))
    add_brick(world, "right", (.016, 0, .00001))
    add_brick(world, "top", (0, 0, HEIGHT+.001))
    names = ("top", "left", "right")
    add_welds(root, names)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    joints = Connections(m, names)
    for step in range(800):
        d.body("top").xfrc_applied[2] = -.28 if 200 < step < 400 else 0
        mujoco.mj_step(m, d)
        joints.update(d)
    assert sorted(joints.held.values()) == [4, 4]
    assert np.max(abs(d.qvel)) < .001
    assert d.body("top").xpos[2] == pytest.approx(HEIGHT, abs=.00005)


@pytest.mark.parametrize("case,count", [(0, 8), (1, 0), (2, 4), (3, 6)])
def test_lab_controls(case, count):
    from simulation.brick_lab import Experiment
    lab = Experiment()
    lab.reset(case)
    advance(lab.bench, .12)
    for key in "678":
        lab.command(ord(key))
        peak = 0.
        for _ in range(420):
            lab.tick()
            peak = max(peak, lab.bench.data.qpos[2])
        assert sum(lab.bench.connections.held.values()) == (0 if key == "8" else count)
        if key == "7" and count:
            assert peak > .005


def test_unpressed_overhang_tips():
    b = Bench(offset=.024)
    advance(b, .30)
    assert not b.connections.held
    assert b.data.body("upper").xmat[8] < .95
    assert b.data.qpos[9] < HEIGHT-.001
