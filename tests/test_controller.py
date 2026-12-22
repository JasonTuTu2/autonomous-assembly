import numpy as np
import pytest
from simulation.environment import Simulation
from robotics.controller import Controller, trajectory


def test_command():
    s = Simulation()
    c = Controller(s)
    with pytest.raises(ValueError):
        c.move([10]*6)
    c.move([.2, 0, 0, 0, 0, .4])
    c.update()
    assert not s.data.ctrl.any()
    s.paused = False
    for goal in [[.2, 0, 0, 0, 0, .4], np.zeros(6)]:
        for _ in range(1700):
            c.update()
            s.step()
        assert not c.busy and not c.error
        np.testing.assert_allclose(c.positions, goal, atol=.003)
        c.home()
    c.stop()
    assert not c.busy


def test_rates():
    for distance in [.1, 2]:
        path = trajectory(np.zeros(6), np.full(6, distance), .001)
        v = np.diff(path, axis=0)/.001
        assert abs(v).max() <= 1
        assert abs(np.diff(v, axis=0)).max() <= .004


def test_rapid_jogs_from_pause():
    from main import manual_command
    sim = Simulation()
    robot = Controller(sim)
    assert sim.paused
    for key in "6662":
        manual_command(robot, ord(key))
    assert not sim.paused
    for _ in range(1200):
        robot.update()
        sim.step()
    np.testing.assert_allclose(np.rad2deg(robot.positions[:2]), [-15, 5], atol=.2)


def test_manual_jog_and_home():
    from main import manual_command
    sim = Simulation()
    robot = Controller(sim)
    sim.paused = False
    for key in "ASDFJ":
        manual_command(robot, ord(key))
        assert not robot.busy
    for index, pair in enumerate(zip("12345", "67890")):
        for key, expected in zip(pair, [np.deg2rad(5), -np.deg2rad(5)]):
            manual_command(robot, ord(key))
            assert list(robot.path)[-1][index] == pytest.approx(expected)
            robot.stop()
    for key, angle in [("1", np.deg2rad(5)), ("6", 0), ("G", 0), ("H", 0)]:
        manual_command(robot, ord(key))
        for _ in range(1500):
            robot.update()
            sim.step()
        assert not robot.busy and not robot.error
        assert robot.positions[0] == pytest.approx(angle, abs=.003)
        assert robot.positions[5] == pytest.approx(.6 if key == "G" else 0, abs=.003)
