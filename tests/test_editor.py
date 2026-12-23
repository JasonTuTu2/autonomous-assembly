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
    assert e.layout() == [[0,0,0,0]]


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
    with pytest.raises(ValueError, match="Edge"):
        e.move(4, 0, 0)
    assert e.held is not None


@pytest.mark.parametrize("key", [glfw.KEY_BACKSPACE, glfw.KEY_0])
def test_clear_then_continue(key):
    e = Editor()
    e.add()
    e.release()
    e.add()
    command(e, key)
    assert e.selected is e.held is None and not e.placed and not e.links.held
    assert not e.data.eq_active.any()
    command(e, glfw.KEY_6)
    command(e, glfw.KEY_ENTER)
    assert e.attached(0) and e.layout() == [[0, 0, 0, 0]]


def test_shared_plate_and_rotated_edges():
    from robotics.assembly import Assembly
    import numpy as np
    e = Editor()
    arm = Assembly()
    for model in (e.model, arm.sim.model):
        plate = model.body("plate")
        assert plate.geomnum[0] == 65
        np.testing.assert_allclose(model.geom_size[plate.geomadr[0], :2], [.032, .032])
    e.add()
    for x, y, turn in [(2, 3, 0), (-2, -3, 0), (3, 2, 1), (-3, -2, 1)]:
        e.move(x, y, turn)
        with pytest.raises(ValueError, match="Edge"):
            command(e, glfw.KEY_7)
        assert e.cursor == (x, y, turn)


def test_free_drops_save_load_and_plan(tmp_path):
    from simulation.planning import from_editor
    e = Editor()
    for _ in range(2):
        command(e, glfw.KEY_6)
        command(e, glfw.KEY_SPACE)
        for _ in range(300):
            e.tick()
    expected = [[0, 0, 0, 0], [0, 0, 0, 1]]
    path = tmp_path / "save.json"
    e.save(path)
    assert not e.links.held
    assert e.instructions() == [(0,0,0,0), (0,0,1,0)]
    assert [row[:4] for row in from_editor(e, execute=True)] == e.instructions()
    assert not e.links.held
    e.select()
    with pytest.raises(ValueError, match="above"):
        e.lift(True)
    e.load(path)
    assert e.layout() == expected


def test_delete_fallen_brick_with_stale_cursor():
    from simulation.target import extract
    e = Editor()
    for _ in range(2):
        e.add()
        e.release()
    e.add()
    e.release(False)
    # Give the loose brick horizontal velocity and let gravity do the rest.
    e.data.qvel[12] = .65
    for _ in range(1000):
        e.tick()
    assert e.selected == 2 and e.placed[2] == e.placed[1]
    assert e.pose(2)[0] > .05 and e.pose(2)[2] < e.pose(1)[2]-.005
    with pytest.raises(ValueError):
        extract(e)
    command(e, glfw.KEY_DELETE)
    assert e.layout() == [[0, 0, 0, 0], [0, 0, 0, 1]]
    assert e.attached(0) and e.attached(1)


def test_viewer_native_reset_then_immediate_add(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import mujoco.viewer
    import numpy as np
    from simulation.editor import run_editor

    frames = []
    actions = iter(["place", "native reset", "place"])

    def launch(model, data, key_callback, **kwargs):
        def running():
            action = next(actions, None)
            if action == "native reset":
                # Backspace handled by the viewer without a Python key event.
                mujoco.mj_resetData(model, data)
                key_callback(glfw.KEY_6)
            elif action == "place":
                if not frames:
                    key_callback(glfw.KEY_6)
                key_callback(glfw.KEY_ENTER)
            return action is not None

        return nullcontext(SimpleNamespace(
            cam=SimpleNamespace(lookat=np.zeros(3)),
            opt=SimpleNamespace(geomgroup=np.ones(6)),
            lock=nullcontext, is_running=running, sync=lambda: None,
            set_texts=lambda texts: frames.append(texts[0][2]),
        ))

    monkeypatch.setattr(mujoco.viewer, "launch_passive", launch)
    run_editor()
    assert "In hand #1" in frames[1]
    assert "1/5 placed, 1 connected" in frames[2]
