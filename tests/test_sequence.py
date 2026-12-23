import pytest

from planning.structure import Brick, Target
from planning.sequence import bottom_up, dependencies, plan


def test_bridge_requires_both_pillars():
    a, b = Brick(-2, 0, 0, 0), Brick(2, 0, 0, 0)
    top = Brick(0, 0, 1, 0)
    target = Target((top, b, a))
    assert dependencies(target)[top] == {a: 4, b: 4}
    assert plan(target).order == bottom_up(target) == (a, b, top)
    assert plan(target).instructions() == [(b.x, b.y, b.layer, b.yaw) for b in (a, b, top)]


def test_backtrack_after_dead_end():
    a, b = Brick(-2, 0, 0, 0), Brick(2, 0, 0, 0)
    solved = plan(Target((a,b)), lambda prefix: "blocked" if prefix == (a,b) else None)
    assert solved.order == (b,a)
    assert (solved.tried, solved.rejected) == (4,1)
    with pytest.raises(ValueError, match="blocked"):
        plan(Target((a,b)), lambda _: "blocked")


def test_unsupported():
    with pytest.raises(ValueError, match="Unsupported"):
        plan(Target((Brick(-2,0,0,0), Brick(2,0,1,0))))


def test_maximum_depth():
    assert [b.layer for b in plan(Target(tuple(Brick(0, 0, i, 90*(i%2))
                                              for i in reversed(range(5))))).order] == list(range(5))
