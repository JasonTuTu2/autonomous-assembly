import numpy as np
import pytest
from robotics.kinematics import Kinematics
from robotics.motion import check_path, straight
from robotics.controller import Controller
from simulation.environment import Simulation


def test_vertical_path():
    s = Simulation()
    k = Kinematics(s.model)
    start = np.r_[k.vertical([.2, 0, .16], np.zeros(5)), .25]
    path = straight(k, start, np.array([.2, 0, .114]), .001)
    check_path(s.model, path)
    assert not s.data.qpos.any()
    for q in path[::50]:
        np.testing.assert_allclose(k.forward(q[:5], np.eye(4))[:2, 3], [.2, 0], atol=1e-5)
    bad = np.r_[k.vertical([.2, 0, .09], start[:5]), .25]
    with pytest.raises(ValueError, match="collision"):
        check_path(s.model, np.array([start, bad]))


def test_timeout():
    s = Simulation()
    c = Controller(s)
    s.paused = False
    c.start(np.ones((1, 6))*.1)
    c.update()
    s.data.time = 1
    c.update()
    assert c.error == "Tracking timeout" and not c.busy


def test_contact_stops_active_command():
    import mujoco
    s = Simulation()
    c = Controller(s)
    c.home()
    s.paused = False
    s.data.qpos[:5] = Kinematics(s.model).vertical([.2, 0, .09], np.zeros(5))
    mujoco.mj_forward(s.model, s.data)
    c.update()
    assert c.error == "Unexpected contact" and not c.busy
