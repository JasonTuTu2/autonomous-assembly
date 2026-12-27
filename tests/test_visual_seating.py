import mujoco
import numpy as np
import pytest

from planning.structure import Brick, Target
from robotics.assembly import Assembly, DEST, HEIGHT, MAX_PRESS
from robotics.grasp import GRIPS
from robotics.recovery import Fault, Issue
from robotics.verification import Tolerance
from robotics.visual_verification import verify_visual_placement
from simulation.cameras import WORKCELL_VIEWS, SimulationCameraStream, camera_editor
from simulation.gap_camera_concept import GAP_CAMERA
from simulation import vision_assembly
from simulation.vision_assembly import VisualCheck, run


BRICK = Brick(0, 0, 0, 90)
SINGLE = Target((BRICK,))


def test_visual_verification_rejects_a_gap_or_stale_or_moving_evidence():
    goal = BRICK.world_pose(np.eye(4))
    baseline = (1., {BRICK: goal})
    result = verify_visual_placement(SINGLE, baseline, (1.2, {BRICK: goal}), Tolerance())
    assert result.mm == 0.

    moved = goal.copy()
    moved[2, 3] += .00048
    with pytest.raises(Fault, match="seating gap"):
        verify_visual_placement(SINGLE, baseline, (1.2, {BRICK: moved}), Tolerance())

    moved[2, 3] = 0.
    moved[0, 3] += .00035
    with pytest.raises(Fault, match="moved between"):
        verify_visual_placement(SINGLE, baseline, (1.2, {BRICK: moved}), Tolerance())
    with pytest.raises(Fault, match="fresh camera captures"):
        verify_visual_placement(SINGLE, baseline, baseline, Tolerance())


def test_visual_verification_checks_the_gap_to_the_observed_support():
    upper = Brick(0, 0, 1, 90)
    poses = {brick: brick.world_pose(np.eye(4)) for brick in (BRICK, upper)}
    poses[BRICK][2, 3] -= .00024
    poses[upper][2, 3] += .00024
    with pytest.raises(Fault, match="seating gap"):
        verify_visual_placement(Target((BRICK, upper)), (1., poses), (1.2, poses), Tolerance())


def test_visual_seating_recovers_from_a_short_press_without_simulator_confirmation(monkeypatch):
    line = Assembly.line
    shortened = False
    captured = set()
    capture = SimulationCameraStream._capture

    def verify_capture(self, now_s, names):
        captured.update(names)
        assert set(names) <= {*WORKCELL_VIEWS, GAP_CAMERA}
        return capture(self, now_s, names)

    def short_first_press(self, phase, xy, z, *args, **kwargs):
        nonlocal shortened
        if phase == "seat" and not shortened:
            shortened = True
            z += .00125
        return (yield from line(self, phase, xy, z, *args, **kwargs))

    def requires_simulator_confirmation(*args, **kwargs):
        pytest.fail("Vision-only seating called a force or simulator pose check")

    monkeypatch.setattr(Assembly, "line", short_first_press)
    monkeypatch.setattr(SimulationCameraStream, "_capture", verify_capture)
    monkeypatch.setattr(Assembly, "contact_seat", requires_simulator_confirmation)
    monkeypatch.setattr(Assembly, "verify", requires_simulator_confirmation)
    monkeypatch.setattr(Assembly, "has_grip", requires_simulator_confirmation)
    monkeypatch.setattr("robotics.assembly.check_supply", requires_simulator_confirmation)
    monkeypatch.setattr("robotics.assembly.confirm", requires_simulator_confirmation)
    trial = run(SINGLE, vision_only_seating=True)
    assert shortened and trial.phase == "verified" and trial.completed == 1
    assert trial.peak_press < MAX_PRESS
    assert captured == {*WORKCELL_VIEWS, GAP_CAMERA}
    build = trial.sim.model
    assert {build.camera(index).name for index in range(build.ncam)} == {*WORKCELL_VIEWS, GAP_CAMERA}
    editor = camera_editor(shared_workcell=True).model
    for name in WORKCELL_VIEWS:
        np.testing.assert_allclose(build.camera(name).pos-editor.camera(name).pos, [*DEST, HEIGHT])
        np.testing.assert_allclose(build.camera(name).quat, editor.camera(name).quat)
        np.testing.assert_array_equal(build.camera(name).fovy, editor.camera(name).fovy)
    assert any(event.issue in (Issue.VISION, Issue.ALIGN) and "unload vertically" in event.action
               for event in trial.recovery.events)


def test_visual_seating_pauses_when_the_released_brick_cannot_be_seen(monkeypatch):
    def occluded(*args):
        raise ValueError("Both placement cameras are occluded")

    monkeypatch.setattr(VisualCheck, "settled_snapshot", occluded)
    with pytest.raises(Fault, match="placement cameras are occluded") as caught:
        run(SINGLE, vision_only_seating=True)
    assert caught.value.issue == Issue.VISION
    assert caught.value.replica["placed"] == 0
    assert caught.value.replica["connected"] is None


def test_vision_pickup_refuses_a_blocked_tray_slot(monkeypatch):
    color_parts = vision_assembly.color_parts

    def obstruct_tray(trial):
        color_parts(trial)
        x, y = trial.supply[0]
        trial.sim.data.joint("part1").qpos[:3] = (x+.019, y, 0.)
        mujoco.mj_forward(trial.sim.model, trial.sim.data)

    monkeypatch.setattr(vision_assembly, "color_parts", obstruct_tray)
    pair = Target((BRICK, Brick(2, 2, 0, 90)))
    with pytest.raises(Fault, match="blocks the pickup clearance") as caught:
        run(pair, vision_only_seating=True)
    assert caught.value.replica["phase"] == "approach"


def test_vision_pickup_requires_an_occupied_jaw_and_a_visual_lift(monkeypatch):
    jaw = Assembly.jaw

    def leave_jaw_open(trial, target):
        if trial.phase == "close":
            target = GRIPS[trial.grips[trial.completed]].opening
        yield from jaw(trial, target)

    with monkeypatch.context() as patch:
        patch.setattr(Assembly, "jaw", leave_jaw_open)
        with pytest.raises(Fault, match="occupied grasp range") as caught:
            run(SINGLE, vision_only_seating=True)
        assert caught.value.issue == Issue.GRASP
        assert caught.value.replica["phase"] == "close"

    pickup_pose = vision_assembly.pickup_pose

    def unconfirmed_lift(trial, index, guess, yaw, **options):
        if trial.phase == "lift":
            return np.r_[guess[:2], 0., yaw]
        return pickup_pose(trial, index, guess, yaw, **options)

    monkeypatch.setattr(vision_assembly, "pickup_pose", unconfirmed_lift)
    with pytest.raises(Fault, match="did not confirm the held brick's lift height") as caught:
        run(SINGLE, vision_only_seating=True)
    assert caught.value.issue == Issue.VISION
    assert caught.value.replica["phase"] == "lift"
