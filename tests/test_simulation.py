import numpy as np
import pytest

from simulation.environment import FREE_SPEED, STALL_TORQUE, Simulation


@pytest.fixture
def sim():
    return Simulation()


def test_follower_geometry(sim):
    m, d = sim.model, sim.data
    assert m.nq == m.nu == 6
    assert m.body("base").jntnum[0] == 0
    assert d.ncon == 0
    assert m.geom("table").contype[0] != 0
    np.testing.assert_allclose(d.site("gripperframe").xpos, [.391362, 0, .226469], atol=2e-5)
    np.testing.assert_allclose(d.xaxis[:5], [
        [0, 0, -1], [0, 1, 0], [0, 1, 0], [0, 1, 0], [-1, 0, 0]
    ], atol=1e-6)
    np.testing.assert_allclose(m.body_mass[1:], [.147, .100006, .103, .104, .079, .087, .012])
    assert np.all(m.body_inertia[1:] > 0)
    assert np.all(m.jnt_limited) and np.all(m.actuator_forcelimited)
    assert np.all(m.actuator_ctrllimited)
    np.testing.assert_allclose(m.actuator_ctrlrange, m.jnt_range)


def test_pause_hold_and_reset(sim):
    sim.step()
    assert sim.data.time == 0
    sim.paused = False
    for _ in range(2000):
        sim.step()
    assert sim.data.time == pytest.approx(2)
    assert sim.data.ncon == 0
    assert 0 < np.max(abs(sim.data.qpos)) < .002
    sim.paused = True
    sim.step()
    assert sim.data.time == pytest.approx(2)
    sim.reset()
    assert sim.paused and sim.data.time == 0
    assert not sim.data.qpos.any() and not sim.data.qvel.any()


@pytest.mark.parametrize("index", range(6))
def test_actuator_response(sim, index):
    sim.paused = False
    d = sim.data
    for target in (.6 if index == 5 else .1, 0.):
        d.ctrl[index] = target
        for _ in range(800):
            sim.step()
            assert np.max(abs(d.actuator_force)) <= STALL_TORQUE + 1e-8
            assert abs(d.qvel[index]) < FREE_SPEED
            assert d.ncon == 0
        assert d.qpos[index] == pytest.approx(target, abs=.003)


def test_drive_torque_vanishes_at_no_load_speed(sim):
    sim.paused = False
    sim.data.qvel[0] = FREE_SPEED
    sim.data.ctrl[0] = 1
    sim.step()
    assert sim.data.actuator_force[0] == pytest.approx(0)
    assert sim.model.actuator_forcerange[0, 0] == -STALL_TORQUE
