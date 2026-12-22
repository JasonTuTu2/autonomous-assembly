import glfw
import pytest
from simulation.editor import Editor, command


def test_controls_and_save(tmp_path):
    path = tmp_path / "target.json"
    e = Editor()
    for key in [54, glfw.KEY_ENTER, 54, glfw.KEY_RIGHT, 55, glfw.KEY_ENTER, 45]:
        command(e, key, path)
    expected = [[0, 0, 0, 0], [1, 0, 90, 1]]
    assert e.layout() == expected
    command(e, 56)
    with pytest.raises(ValueError, match="above"):
        e.lift(True)
    e.select()
    e.lift()
    e.move(3, 2, 1)
    e.release()
    assert e.layout()[1] == [3, 2, 90, 0]
    e.lift(True)
    assert len(e.placed) == 1
    e.reset()
    command(e, 61, path)
    assert e.layout() == expected
    path.write_text('{"version":1, "placements":[[0,0,0,4]]}')
    with pytest.raises(ValueError):
        e.load(path)
    assert e.layout() == expected


def test_free_release():
    e = Editor()
    e.add()
    with pytest.raises(ValueError):
        e.move(5, 0, 0)
    e.release(False)
    assert e.pose(0)[2] > .005
    for _ in range(250):
        e.tick()
    assert abs(e.pose(0)[2]) < .0001
    assert not e.attached(0)
    with pytest.raises(ValueError):
        e.layout()


def test_tower():
    e = Editor()
    for i in range(5):
        e.add()
        e.move(0, 0, i%2)
        e.release()
    assert e.layout()[-1][-1] == 4
    with pytest.raises(ValueError):
        e.add()


def test_handoff_order_and_bounds():
    e = Editor()
    for turn in [1, 0]:
        e.add()
        e.move(0, 0, turn)
        e.release()
    assert e.instructions() == [(0, 0, 0, 90), (0, 0, 1, 0)]
    e.add()
    e.move(4, 0, 0)
    e.release()
    with pytest.raises(ValueError, match="central"):
        e.instructions()
