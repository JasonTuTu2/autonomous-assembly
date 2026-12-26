import numpy as np
import pytest

from planning.structure import Brick, Target
from planning.sequence import plan
from simulation.editor import Editor
from simulation.planning import StabilityCheck, from_editor, structural_plan
from simulation.target import extract


def build(placements):
    editor = Editor()
    for x, y, turn in placements:
        editor.add()
        editor.move(x, y, turn)
        editor.release()
    return editor


def test_independent_of_order(tmp_path):
    pillars = [(0, 2, 1), (0, -2, 1)]
    left = build([*pillars, (0, 0, 1)])
    right = build([*reversed(pillars), (0, 0, 1)])
    assert left.layout() != right.layout()
    first, second = extract(left), extract(right)
    assert first.target.dumps() == second.target.dumps()
    before = left.data.qpos.copy()
    flags = left.data.eq_active.copy()
    result = plan(first.target, StabilityCheck())
    assert result.instructions() == [(0, -2, 0, 90), (0, 2, 0, 90), (0, 0, 1, 90)]
    np.testing.assert_array_equal(before, left.data.qpos)
    np.testing.assert_array_equal(flags, left.data.eq_active)
    assert [row[:4] for row in from_editor(left, execute=True)] == result.instructions()
    export = tmp_path / "phase3.json"
    from_editor(right, path=export)
    assert Target.loads(export.read_text()) == first.target


def test_editor_and_arm_share_bounds():
    with pytest.raises(ValueError, match="Edge"):
        build([(4, 0, 0)])
    with pytest.raises(ValueError, match="8x8"):
        Brick(4, 0, 0, 0)
    tower = build([(0,0,i%2) for i in range(5)])
    assert len(plan(extract(tower).target, StabilityCheck()).order) == 5
    assert len(from_editor(tower, execute=True)) == 5


def test_trial_handles_a_changed_branch():
    check = StabilityCheck()
    a, b = Brick(-2,0,0,0), Brick(2,0,0,0)
    assert check((a,)) is None
    assert check((a, Brick(2,0,1,0)))  # misses its only support
    assert check((b,)) is None
    assert check((b,a)) is None


def test_access_changes_grip_for_side_by_side_jaw_obstruction():
    from robotics.access import AccessCheck
    check = AccessCheck(2)
    a, b = Brick(-1, 0, 0, 90), Brick(1, 0, 0, 90)
    assert check((a,)) is None
    with pytest.raises(ValueError, match="collision"):
        check.screen((a,b), "width", check.routes[(a,)][0])
    assert check((a, b)) is None
    assert check.selected((a,b)) == ("width", "length")


@pytest.mark.parametrize("axis", [0, 1])
def test_visual_slot_plan_places_center_before_either_side(axis):
    if axis == 0:
        left, center, right = Brick(-3, 0, 0, 90), Brick(0, 0, 0, 0), Brick(3, 0, 0, 90)
    else:
        left, center, right = Brick(0, -3, 0, 0), Brick(0, 0, 0, 90), Brick(0, 3, 0, 0)
    upper = Brick(0, 0, 1, center.yaw)
    result = structural_plan(Target((right, upper, center, left)),
                             robot=True, prefer_open_slots=True)
    assert result.order[0] == center
    assert set(result.order[1:3]) == {left, right}
    assert result.order[3] == upper
