"""Robot-plan handoff and physical end-grip regressions."""
import numpy as np
import pytest

from planning.structure import Brick, Target
from robotics.assembly import Assembly, MAX_PRESS
from simulation.planning import structural_plan


def execute(trial):
    trial.sim.paused = False
    phases = []
    touched = set()
    for _ in trial.run():
        if not phases or phases[-1] != trial.phase:
            phases.append(trial.phase)
        if trial.phase == "transfer" and trial.grips[trial.completed] == "length":
            d = trial.sim.data
            part = d.body(trial.active)
            assert part.xpos[2] > .035
            for c in d.contact:
                pair = set(trial.sim.model.geom_bodyid[c.geom])
                if trial.active in pair and pair & trial.fingers:
                    local = (c.pos-part.xpos) @ part.xmat.reshape(3,3)
                    if abs(local[0]) > .015:
                        touched.add(np.sign(local[0]))
    assert touched == {-1, 1}
    assert phases[-5:] == ["release", "clear", "retract", "stability", "return home"]
    assert trial.phase == "verified" and trial.completed == len(trial.names)
    assert not trial.robot.gripping
    assert not any(trial.fingers & bodies for bodies, _ in trial.contacts())
    assert trial.peak_press <= MAX_PRESS
    assert trial.result.mm <= .5 and trial.result.degrees <= 1
    assert not trial.recovery.events
    print(trial.grips, trial.result, trial.peak_press)


@pytest.mark.parametrize("yaw", [0, 90])
def test_end_grip_release(yaw):
    target = Target((Brick(0,0,0,yaw),))
    execute(Assembly([(0,0,0,yaw,"length")], target=target))


@pytest.mark.parametrize("yaw", [0, 90])
def test_planned_adjacent_pair(yaw):
    target = Target(tuple(Brick(x if yaw else 0, 0 if yaw else x, 0, yaw) for x in (-1,1)))
    plan = structural_plan(target, robot=True)
    assert plan.grips == ("width", "length")
    trial = Assembly(plan.instructions(), target=target)
    execute(trial)
    trial.reset()
    assert trial.grips == plan.grips
