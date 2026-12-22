import pytest
from robotics.block import BlockTrial


@pytest.mark.parametrize("source, torque, speed", [
    ((.20, .05), .16, .055),
    ((.22, .035), .19, .075),
    ((.19, .025), .18, .045),
])
def test_transfer(source, torque, speed):
    trial = BlockTrial(source, torque=torque, speed=speed)
    trial.sim.paused = False
    peak = 0.
    for _ in trial.run():
        peak = max(peak, trial.block[2])
    print(source, peak, trial.error_mm)
    assert peak > .048 and trial.error_mm <= 3
    assert trial.phase == "verified"


@pytest.mark.parametrize("torque", [.055, .14])
def test_weak_grip(torque):
    trial = BlockTrial((.19, .025), torque=torque, speed=.045)
    trial.sim.paused = False
    with pytest.raises(RuntimeError, match="grip|lift"):
        for _ in trial.run():
            pass
