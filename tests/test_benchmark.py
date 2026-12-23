import json
import pytest

from benchmarks.summary import ROOT, summarize
from planning.structure import Brick, Target
from robotics.assembly import Assembly
from robotics.recovery import Fault, Issue


def test_disjoint_frozen_targets():
    def layouts(split):
        cases = json.loads((ROOT / (split+".json")).read_text())
        positive = [c for c in cases if c["group"] == "positive"]
        targets = {Target(tuple(Brick(*pose) for pose in c["poses"])) for c in positive}
        assert len(targets) == len(positive)
        return targets
    heldout = layouts("heldout")
    assert not heldout & layouts("development")
    assert len(heldout) >= 20
    assert {len(t.bricks) for t in heldout} == set(range(1, 6))
    for name in ("first-run", "replay", "final"):
        result = summarize(ROOT / (name+".jsonl"))
        assert result["controls"] == result["rejected_controls"] == 4
        assert result["worst_pass_mm_xy"] <= .5
        assert result["worst_pass_degrees"] <= 1.


def test_blocked_goal_never_forces_motion():
    trial = Assembly(obstacles=[((.20, .05, .085), (.04, .035, .025))])
    trial.sim.paused = False
    with pytest.raises(Fault) as err:
        next(trial.run())
    assert err.value.issue == Issue.COLLISION
    assert trial.sim.data.time == 0 and trial.sim.paused
