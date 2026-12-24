from dataclasses import replace

import numpy as np
import pytest

from perception.camera import validate_pair
from perception.layout import Estimate
from perception.tracking import PoseTracker
from planning.structure import Brick, Target
from robotics.recovery import Fault, Issue
from simulation.camera_effects import Effects, perturb
from simulation.cameras import capture_simulation
from simulation.vision_assembly import VisualCheck, run


def test_tracker_preserves_ids_and_does_not_return_stale_observations():
    brick = Brick(0, 0, 0, 0)
    first = Estimate(0, brick, np.zeros(3), 0., 0.)
    second = replace(first, position=np.array([.03, 0, 0]))
    tracker = PoseTracker()
    assert [track.id for track in tracker.update([first, second], .1)] == [0, 1]
    assert [track.id for track in tracker.update([second, first], .2)] == [1, 0]
    assert tracker.update([], .3) == ()
    with pytest.raises(ValueError, match="fresh"):
        tracker.update([first], .3)
    assert tracker.update([first], .6)[0].id == 2


def test_single_brick_with_visual_pickup_alignment_and_replica_check():
    trial = run(Target((Brick(0, 0, 0, 90),)), visual_pickup=True, visual_align=True)
    assert trial.phase == "verified"
    assert trial.visual_check.confirmed == 1
    assert trial.error_mm <= .5 and trial.angle_deg <= 1


def test_visual_check_recaptures_after_dropout_and_rejects_persistent_stale_frames():
    trial = run(Target((Brick(0, 0, 0, 90),)))
    rng = np.random.default_rng(42)
    calls = []

    def transient(sim):
        calls.append(sim.data.time)
        frames = capture_simulation(sim)
        return perturb(frames, Effects(noise=.2, exposure=.95), rng,
                       missing=("oblique",) if len(calls) == 1 else ())

    monitor = VisualCheck(capture_views=transient)
    list(monitor(trial, 1))
    assert len(calls) == 2 and calls[1] > calls[0] and monitor.confirmed == 1

    def stale(sim):
        return perturb(capture_simulation(sim), Effects(latency_s=.5), rng)

    monitor = VisualCheck(capture_views=stale)
    with pytest.raises(Fault, match="stale") as exc:
        list(monitor(trial, 1))
    assert exc.value.issue == Issue.VISION
    assert monitor.confirmed == 0

def test_held_pose_checks_clipping_after_fit():
    from dataclasses import replace

    from perception.layout import locate_color
    from simulation.cameras import camera_spec, camera_specs
    from simulation.editor import Editor, make_model

    # Pixel bounds from the first alignment in side-by-side-004.
    # The overhead view was blocked and the gripper hid the top of one side view.
    specs = camera_specs() + [camera_spec("alignment", [.11, .085, .09], [0, 0, 0])]
    editor = Editor(make_model(cameras=specs))
    frames = capture_simulation(editor, names=("oblique", "alignment"))
    observations = []
    for frame, (left, top, right, bottom) in zip(
            frames, [(304, 155, 382, 241), (269, 172, 369, 259)], strict=True):
        rgb = np.zeros_like(frame.rgb)
        rgb[top:bottom+1, left:right+1, 0] = 255
        observations.append(replace(frame, rgb=rgb))
    pose = locate_color(observations, 0, np.array([.008, .016, .005, 0.]))
    truth = np.array([.007960733, .017457397, .003025442])
    assert np.linalg.norm(pose[:3]-truth) < .0006

def test_contact_guided_seating_unloads_and_retries_touching_bricks():
    from robotics.assembly import MAX_PRESS
    from robotics.recovery import Issue

    target = Target((Brick(1, 2, 0, 0), Brick(1, 0, 0, 0)))
    trial = run(target, visual_pickup=True, visual_align=True)
    assert trial.phase == "verified"
    assert trial.peak_press <= MAX_PRESS
    assert any(event.issue == Issue.CONNECTION and "unload" in event.action
               for event in trial.recovery.events)
