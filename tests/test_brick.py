import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from simulation.brick import HEIGHT, MASS, STUD_XY, add_brick


def scene(offset=0., yaw=0., gap=.005):
    root = ET.fromstring('<mujoco><option timestep=".0005"/><worldbody>'
                         '<geom type="plane" size=".2 .2 .01"/></worldbody></mujoco>')
    world = root.find("worldbody")
    add_brick(world, "lower", (0, 0, .00001))
    add_brick(world, "upper", (offset, 0, HEIGHT+gap), yaw)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_geometry():
    m, d = scene()
    assert m.njnt == 2
    assert np.allclose(m.body_mass[1:], MASS, atol=1e-10)
    assert np.all(m.body_inertia[1:] > 0)
    np.testing.assert_allclose(m.geom("lower_view_roof").size[:2]*2, [.0318, .0158])
    for i, xy in enumerate(STUD_XY):
        stud = m.geom(f"lower_view_stud{i}")
        assert not stud.contype[0]
        np.testing.assert_allclose(stud.pos, [*xy, .0104])
        np.testing.assert_allclose(stud.size[:2], [.0024, .0008])
    assert not d.ncon


@pytest.mark.parametrize("offset,yaw", [(0, 0), (.008, 0), (0, np.pi/2)])
def test_aligned_insertion(offset, yaw):
    m, d = scene(offset, yaw, gap=.00005)
    assert not d.ncon
    mujoco.mj_step(m, d, nstep=600)
    assert d.qpos[9] - d.qpos[2] == pytest.approx(HEIGHT, abs=.00005)
    assert np.max(abs(d.qvel)) < .01


def test_misalignment_hits_solid_geometry():
    m, d = scene(.003, gap=.0003)
    assert d.ncon > 0


def test_falling_and_sliding():
    m, d = scene(.06, gap=.025)
    d.qvel[6] = .1
    mujoco.mj_step(m, d, nstep=100)
    assert d.qpos[9] < .025 and d.qpos[7] > .064
    mujoco.mj_step(m, d, nstep=1000)
    assert abs(d.qpos[9]) < .00005
    assert abs(d.qvel[6]) < .001
