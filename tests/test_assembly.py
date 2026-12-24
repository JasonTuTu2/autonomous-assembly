"""Regression tests for deterministic Phase 2 sequences."""
import numpy as np
import pytest

from robotics.assembly import Assembly, MAX_PRESS, SEQUENCES


@pytest.mark.parametrize("name", SEQUENCES)
def test_supplied_order(name):
    trial = Assembly(SEQUENCES[name])
    trial.sim.paused = False
    lifted = set()
    for _ in trial.run():
        if trial.phase == "transfer":
            assert trial.sim.data.body(trial.active).xpos[2] > .035
            lifted.add(trial.active)
    assert lifted == trial.parts
    assert trial.completed == len(trial.names)
    assert trial.phase == "verified"
    np.testing.assert_allclose(trial.robot.positions, np.zeros(6), atol=.003)
    assert .08 <= trial.peak_press <= MAX_PRESS
    assert trial.error_mm <= .5 and trial.angle_deg <= 1.5
    print(name, trial.error_mm, trial.angle_deg, trial.peak_press)
    trial.reset()
    assert trial.sim.paused and not trial.links.held
    assert not trial.sim.data.eq_active.any()


def test_invalid_instructions():
    for rows in ([], [(0, 0, 0)]*4, [(0, 4, 0)], [(0, 0, 0, 45)]):
        with pytest.raises(ValueError):
            Assembly(rows)


def test_unattached_rejected():
    trial = Assembly()
    trial.active = trial.sim.model.body("part0").id
    with pytest.raises(RuntimeError, match="grip"):
        trial.check_grip()
    with pytest.raises(RuntimeError, match="connect"):
        trial.verify(1)
    assert np.allclose(trial.sim.data.qvel, 0)


def test_weak_jaw_and_finger_contact():
    from robotics.assembly import OPEN, TORQUE
    trial = Assembly()
    sim = trial.sim
    trial.active = sim.model.body("part0").id
    # Isolated initialization directly above the source. All later motion uses torque.
    pose = trial.kin.vertical([.1965, .05, .1065], np.zeros(5))
    sim.data.qpos[:6] = sim.data.ctrl[:] = np.r_[pose, OPEN]
    sim.paused = False
    sim.data.ctrl[5] = -.025
    sim.jaw_limit = .05
    for _ in range(1400):
        sim.step()
    with pytest.raises(RuntimeError, match="grip"):
        trial.check_grip()
    sim.jaw_limit = TORQUE
    for _ in range(3500):
        sim.step()
    trial.check_grip()
    assert trial.unexpected()  # No intentional-contact exemption in this test.
    assert abs(sim.data.qpos[6]-.2) > .0002
