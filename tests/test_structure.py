import numpy as np
import pytest

from planning.structure import Brick, Target, frame, yaw_matrix
from simulation.editor import Editor
from simulation.target import extract


def test_rotated_frames():
    source = frame([.4, -.1, .2], yaw_matrix(37))
    dest = frame([.2, .3, .1], yaw_matrix(90))
    b = Brick(2, -1, 1, 90)
    measured = Brick.measure(b.world_pose(source), source)
    np.testing.assert_allclose(measured.world_pose(dest)[:3, 3], [.208, .316, .1096])
    np.testing.assert_allclose(measured.world_pose(dest)[:3, :3], yaw_matrix(180))
    assert Brick.measure(frame([0,0,0], yaw_matrix(-90)), np.eye(4)).yaw == 90


def test_invalid_poses():
    for pose in (frame([.001, 0, 0], np.eye(3)), frame([0,0,0], yaw_matrix(45)),
                 frame([0,0,0], np.diag([1,-1,-1]))):
        with pytest.raises(ValueError):
            Brick.measure(pose, np.eye(4))


def test_grid_and_serialization():
    a, b = Brick(0, 0, 0, 0), Brick(0, 0, 1, 90)
    assert len(a.footprint & b.footprint) == 4
    assert Target.loads(Target((b, a)).dumps()) == Target((a, b))
    for bad in ((), (a, a), (a, Brick(1, 0, 0, 90))):
        with pytest.raises(ValueError):
            Target(bad)
    with pytest.raises(ValueError):
        Target.loads('{"version":1,"placements":[]}')
    with pytest.raises(ValueError):
        Brick(5, 0, 0, 0)


def test_live_state_overrides_editor_history():
    e = Editor()
    e.add()
    e.move(-1, 1, 1)
    e.release()
    e.placed[0] = (3, 3, 0)
    snap = extract(e)
    assert snap.target == Target((Brick(-1, 1, 0, 90),))
    assert snap.welds == (("plate", "brick1", 8),)
    assert np.allclose(snap.poses["brick1"][:2, 3], [-.008,.008], atol=.0001)


def test_reject_unfinished():
    e = Editor()
    e.add()
    with pytest.raises(ValueError):
        extract(e)
    e.release(False)
    assert extract(e).welds == ()
    with pytest.raises(ValueError, match="loose"):
        extract(e, require_connections=True)
