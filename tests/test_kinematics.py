import mujoco
import numpy as np
from robotics.kinematics import Kinematics
from simulation.environment import Simulation


def test_forward():
    s = Simulation()
    k = Kinematics(s.model)
    for q in np.random.default_rng(12).uniform(*k.bounds, size=(50, 5)):
        s.data.qpos[:5] = q
        mujoco.mj_forward(s.model, s.data)
        site = s.data.site("gripperframe")
        pose = k.forward(q)
        np.testing.assert_allclose(pose[:3, 3], site.xpos, atol=1e-10)
        np.testing.assert_allclose(pose[:3, :3], site.xmat.reshape(3, 3), atol=1e-10)


def test_vertical():
    import pytest
    k = Kinematics(Simulation().model)
    for xyz in [[.2, .04, .114], [.22, -.055, .16]]:
        q = k.vertical(xyz, np.zeros(5))
        pose = k.forward(q, np.eye(4))
        np.testing.assert_allclose(pose[:3, 3], xyz, atol=1e-4)
        np.testing.assert_allclose(pose[:3, :3], np.eye(3), atol=.002)
    with pytest.raises(ValueError):
        k.vertical([1., 0, 0], np.zeros(5))
