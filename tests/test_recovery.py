"""Exercise the real controller and simulated contacts with repeatable faults."""
import numpy as np
import pytest

from robotics.assembly import Assembly, MAX_PRESS, TORQUE
from robotics.recovery import Fault, Issue, check_supply
from simulation.connections import Clutch
from simulation.drop_demo import drop_demo


@pytest.mark.parametrize("issue", [Issue.GRASP, Issue.DROP, Issue.CONNECTION, Issue.ALIGN])
def test_recovered_placement(issue):
    trial = Assembly()
    trial.sim.paused = False
    d = trial.sim.data
    sequence = drop_demo(trial) if issue == Issue.DROP else trial.run()
    phases = []
    original = trial.line

    def biased_move(phase, xy, *args):
        # A bad first command, with the brick still carried by friction.
        if issue == Issue.ALIGN and phase == "correct" and not trial.recovery.events:
            xy += [.0005, 0.]
        yield from original(phase, xy, *args)

    trial.line = biased_move
    for _ in sequence:
        if not phases or phases[-1] != trial.phase:
            phases.append(trial.phase)
        first = not trial.recovery.events
        if issue == Issue.GRASP:
            trial.sim.jaw_limit = .05 if trial.phase == "close" and first else TORQUE
        elif issue == Issue.CONNECTION and trial.phase == "release" and first:
            d.eq_active[:] = False

    assert [e.issue for e in trial.recovery.events] == [issue]
    assert trial.phase == "verified" and trial.completed == 1
    assert d.eq_active.any() and trial.peak_press <= MAX_PRESS
    assert trial.recovery.events[0].seconds < d.time < 60.
    if issue in (Issue.GRASP, Issue.DROP):
        assert "retreat" in phases and phases.count("close") == 2
    if issue == Issue.CONNECTION:
        assert phases.count("release") == 2


@pytest.mark.parametrize("issue", [Issue.GRASP, Issue.OVERLOAD])
def test_persistent_fault(issue):
    trial = Assembly()
    trial.sim.paused = False
    if issue == Issue.OVERLOAD:
        trial.links.settings = Clutch(press=10.)
    with pytest.raises(Fault) as caught:
        for _ in trial.run():
            if issue == Issue.GRASP:
                trial.sim.jaw_limit = .05 if trial.phase == "close" else TORQUE
    assert caught.value.issue == issue
    assert len(trial.recovery.events) == (3 if issue == Issue.GRASP else 1)
    assert trial.sim.paused and trial.recovery.terminal and not trial.robot.busy
    assert trial.completed == 0 and trial.recovery.events[-1].action == "halt"
    with pytest.raises(RuntimeError, match="Reset"):
        next(trial.run())
    trial.reset()
    assert not trial.recovery.terminal and not trial.recovery.events


def test_limits_and_unusable_supply():
    trial = Assembly([(0,0,0), (0,0,1), (0,0,2)])
    trial.active = trial.sim.model.body("part0").id
    trial.sim.data.body("part0").xpos[1] = -.06
    with pytest.raises(Fault, match="pickup area"):
        check_supply(trial)
    retry = trial.recovery.retry
    for trial.completed in [0, 0, 1, 1]:
        retry(trial, Fault(Issue.GRASP, "miss"), "re-pick")
    trial.completed = 2
    with pytest.raises(Fault, match="limit"):
        retry(trial, Fault(Issue.GRASP, "miss"), "re-pick")
    trial.deadline = -1.
    with pytest.raises(Fault, match="timeout"):
        trial.check_state()
    trial.sim.data.qpos[0] = np.nan
    with pytest.raises(Fault, match="invalid"):
        trial.check_state()


@pytest.mark.parametrize("issue", [Issue.COLLISION, Issue.DISTURBED])
def test_empty_gripper_replans_after_transient_sensor_fault(issue):
    rows = [(0, 0, 0), (0, 0, 1)] if issue == Issue.DISTURBED else [(0, 0, 0)]
    trial = Assembly(rows)
    trial.sim.paused = False
    actual = trial.unexpected
    injected = False

    def transient_contact():
        nonlocal injected
        if issue == Issue.COLLISION and ready() and not injected:
            injected = True
            return True
        return actual()

    def ready():
        return (trial.phase == "descend" and trial.completed == len(rows)-1
                and trial.sim.data.body("gripper").xpos[2] < .135)

    trial.unexpected = transient_contact
    phases = set()
    for _ in trial.run():
        phases.add(trial.phase)
        if (issue == Issue.DISTURBED and ready() and not injected
                and trial.sim.data.time >= trial.next_monitor):
            # One bad derived pose sample. MuJoCo recomputes it from the joints.
            trial.sim.data.body("part0").xpos[0] += .0012
            injected = True
    assert injected and {"retreat", "settle"} <= phases
    assert [e.issue for e in trial.recovery.events] == [issue]
    assert trial.completed == len(rows) and trial.phase == "verified"


def test_contact_that_persists_does_not_trigger_blind_retreat():
    trial = Assembly()
    trial.sim.paused = False
    trial.unexpected = lambda: trial.phase in ("descend", "settle")
    with pytest.raises(Fault, match="unexpected contact"):
        for _ in trial.run():
            assert trial.phase != "retreat"
    assert trial.sim.paused and trial.completed == 0


def test_detached_support_is_not_reported_as_connected():
    trial = Assembly([(0, 0, 0), (0, 0, 1)])
    trial.completed = 1
    trial.phase = "descend"
    edge = next(k for k, pair in trial.links.pairs.items()
                if pair == (trial.plate, trial.sim.model.body("part0").id))
    trial.links.held[edge] = 8
    trial.sim.data.eq_active[edge] = False
    trial.links.update(trial.sim.data)
    assert edge not in trial.links.held
    with pytest.raises(Fault, match="detached"):
        trial.check_state()


def test_operator_stop_latches():
    trial = Assembly()
    trial.sim.paused = False
    trial.recovery.halt(trial, Fault(Issue.CANCEL, "Cancelled"))
    with pytest.raises(RuntimeError, match="Reset"):
        next(trial.run())
    assert trial.sim.paused and not trial.robot.busy
    assert trial.recovery.events[-1].issue == Issue.CANCEL


def test_motion_probe_cannot_change_live_state():
    trial = Assembly()
    probe = trial.motion_probe()
    np.testing.assert_equal(probe.sim.data.qpos, trial.sim.data.qpos)
    probe.sim.data.qpos[0] += .1
    probe.sim.model.actuator_forcerange[:] = 0
    probe.links.held[0] = 4
    probe.recovery.attempts["part0"] = 1
    assert probe.sim.data.qpos[0] != trial.sim.data.qpos[0]
    assert trial.sim.model.actuator_forcerange.any()
    assert not trial.links.held and not trial.recovery.attempts
