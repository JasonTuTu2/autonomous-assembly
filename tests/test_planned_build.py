"""End-to-end regression for a crossed support followed by an offset placement."""
from robotics.assembly import Assembly
from simulation.editor import Editor
from simulation.planning import from_editor


def test_measured_support_rotation():
    editor = Editor()
    for x, turn in [(0, 1), (0, 0), (-1, 0)]:
        editor.add()
        editor.move(x, 0, turn)
        editor.release()
    robot = Assembly(from_editor(editor, execute=True))
    robot.sim.paused = False
    for _ in robot.run():
        pass
    print("Crossed stack", robot.completed, robot.error_mm, robot.angle_deg, robot.peak_press)
    assert robot.completed == 3 and robot.phase == "verified"
    assert robot.peak_press <= 4.0
