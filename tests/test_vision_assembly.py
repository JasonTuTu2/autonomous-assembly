from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from perception.camera import validate_pair
from perception.wrist_alignment import fit_body_edges, fit_faces, fit_pair, fit_settled_pose
from robotics.assembly import Assembly, DEST, HEIGHT, scene
from robotics.routing import clear
from perception.layout import PALETTE, Estimate, boxes, color_labels
from perception.stream import FrameStream
from perception.tracking import PoseTracker
from planning.structure import Brick, Target
from robotics.recovery import Fault, Issue
from simulation.camera_effects import Effects, perturb
from simulation.cameras import (OVERHEAD_BACKUPS, SimulationCameraStream, camera_editor, camera_spec,
                                camera_specs, capture_simulation, overhead_backup_specs)
from simulation.environment import Simulation
from simulation.gap_camera_concept import (GAP_CAMERA, SIDE_LENSES, concept_scene, gap_camera_spec,
                                           place_preview)
from simulation.target import plate_frame
from simulation.vision_assembly import (ViewerClosed, VisualCheck, build_replica, color_parts,
                                        plate_views, recovery_pose, run)


def test_compliant_mount_keeps_jaw_in_actuator_order():
    robot = Assembly(compliant=True)
    model = robot.sim.model
    assert robot.robot.qpos_indices[-1] == model.joint("gripper").qposadr[0]
    assert model.body("compliant_fingers").id in robot.fingers
    assert clear(robot, [robot.robot.positions])


def test_wrist_camera_moves_rigidly_with_gripper():
    spec = dict(camera_spec("wrist-test", [-.07, -.055, -.077], [-.005, 0., -.108]),
                mount="gripper")
    trial = Assembly(cameras=[spec])
    model, data = trial.sim.model, trial.sim.data
    camera = model.camera("wrist-test")
    gripper = data.body("gripper")
    assert camera.bodyid[0] == gripper.id
    mujoco.mj_forward(model, data)
    before = data.cam_xpos[camera.id].copy()
    data.qpos[4] += .4
    mujoco.mj_forward(model, data)
    assert np.linalg.norm(data.cam_xpos[camera.id]-before) > .01
    local = gripper.xmat.reshape(3, 3).T @ (data.cam_xpos[camera.id]-gripper.xpos)
    np.testing.assert_allclose(local, camera.pos, atol=1e-9)


def test_low_wrist_rgb_resolves_the_crossed_brick_interface():
    sim = concept_scene()
    color_parts(SimpleNamespace(sim=sim, stock_names=("part0", "part1")))
    offsets = ([.00011, .00009, .000087], [-.00006, -.00003, -.0017])
    angles = ([0., -.094, -.44], [90., -.22, -1.74])
    for index, (offset, ypr) in enumerate(zip(offsets, angles, strict=True)):
        pose = sim.data.joint(f"part{index}").qpos
        pose[:3] += offset
        pose[3:] = np.roll(Rotation.from_euler("ZYX", ypr, degrees=True).as_quat(), 1)
    mujoco.mj_forward(sim.model, sim.data)
    view, = capture_simulation(sim, names=(GAP_CAMERA,))
    held_seed = np.array([0., 0., 12., 90., 0., 0.])
    support_seed = np.full(6, 1e-14)
    (held, _), (support, _) = fit_pair(view, 1, 0, held_seed, support_seed)
    origin = plate_frame(sim.data)[:3, 3]
    for index, pose in enumerate((support, held)):
        truth = (sim.data.body(f"part{index}").xpos-origin)*1000
        np.testing.assert_allclose(pose[:3], truth, atol=.15)
        np.testing.assert_allclose(pose[3:], angles[index], atol=.5)
    with pytest.raises(ValueError, match="Both bricks"):
        fit_pair(replace(view, rgb=np.zeros_like(view.rgb)), 1, 0, held_seed, support_seed)


@pytest.mark.parametrize("yaw", [0, 90])
def test_wrist_face_pair_resolves_both_axes_at_first_stud_height(yaw):
    names = ("part0", "part1")
    cameras = [gap_camera_spec(lens, name=name) for name, lens in SIDE_LENSES.items()]
    sim = Simulation(scene(names, cameras=cameras))
    color_parts(SimpleNamespace(sim=sim, stock_names=names))
    gap = .0016
    place_preview(sim, gap, yaw)
    held_pose = sim.data.joint("part1").qpos
    held_pose[:2] += [.00022, -.00014]
    angles = [yaw+.3, -.3, -1.1]
    held_pose[3:] = np.roll(Rotation.from_euler("ZYX", angles, degrees=True).as_quat(), 1)
    mujoco.mj_forward(sim.model, sim.data)
    views = capture_simulation(sim, names=tuple(SIDE_LENSES))
    noisy = views[0].rgb.copy()
    noisy[400:403, 500:503] = [0, 0, 255]
    views = (replace(views[0], rgb=noisy), views[1])
    seed = np.array([0., 0., (HEIGHT+gap)*1000, yaw, 0., 0.])
    (held, _), (support, _) = fit_faces(views, 1, seed, support_color=0, support_seed=np.zeros(6))
    np.testing.assert_allclose(held[:3]-support[:3], [.22, -.14, (HEIGHT+gap)*1000], atol=.16)
    np.testing.assert_allclose(held[3:], angles, atol=.4)
    blank = replace(views[1], rgb=np.zeros_like(views[1].rgb))
    with pytest.raises(ValueError, match="Held brick is obscured"):
        fit_faces((views[0], blank), 1, seed)


def test_replica_plate_crop_excludes_unused_supply_in_oblique_view():
    origin = np.r_[DEST, HEIGHT]
    trial = Assembly(((0, 0, 0, 0), (0, 0, 1, 90), (0, 0, 2, 0)),
                     cameras=camera_specs(origin))
    color_parts(trial)
    data = trial.sim.data
    data.joint("part0").qpos[:] = [*origin, 1., 0., 0., 0.]
    mujoco.mj_forward(trial.sim.model, data)
    view, = capture_simulation(trial.sim, names=("oblique",))
    assert {0, 2} <= boxes(view.rgb).keys()
    cropped, = plate_views((view,), max_layer=1)
    assert set(boxes(cropped.rgb)) == {0}


def test_replica_viewer_lists_and_receives_wrist_faces_without_pair_control(monkeypatch):
    from contextlib import nullcontext

    target = Target((Brick(0, 0, 0, 0),))

    def open_viewer(trial, names, primary):
        assert {GAP_CAMERA, *SIDE_LENSES} <= set(names)
        assert set(OVERHEAD_BACKUPS) <= set(names)
        assert set(primary).isdisjoint(SIDE_LENSES)
        assert all(trial.sim.model.camera(name).bodyid[0] == trial.sim.model.body("gripper").id
                   for name in SIDE_LENSES)

        def publish(frames):
            assert {frame.camera.name for frame in frames} == set(names)-OVERHEAD_BACKUPS.keys()

        return nullcontext(SimpleNamespace(publish=publish, is_running=lambda: False))

    monkeypatch.setattr("simulation.replica_viewer.ReplicaViewer", open_viewer)
    with pytest.raises(ViewerClosed):
        build_replica(target, [(0, 0, 0, 0)], None, True, False, False, True, final_align=True,
                      viewer=True, wrist_align=True)


def test_overhead_view_switches_when_the_gripper_blocks_the_plate():
    from simulation.replica_viewer import OverheadView, REQUIRED_COVERAGE

    origin = np.r_[DEST, HEIGHT]
    specs = [*camera_specs(origin), *overhead_backup_specs(origin)]
    trial = Assembly(cameras=specs)
    model, data = trial.sim.model, trial.sim.data
    selector = OverheadView(model, [spec["name"] for spec in specs])
    original = model.geom_group.copy()

    for xy, expected in (([.20, .075], "overhead"), (DEST, "overhead-high-rear"),
                         ([.20, .075], "overhead")):
        data.qpos[:5] = trial.kin.vertical(np.r_[xy, .158], data.qpos[:5])
        mujoco.mj_forward(model, data)
        camera, coverage = selector.choose(model, data)
        assert camera == expected and coverage >= REQUIRED_COVERAGE
        np.testing.assert_equal(model.geom_group, original)


def test_camera_stream_refreshes_and_rejects_old_observations():
    editor = camera_editor()
    with SimulationCameraStream(editor) as stream:
        with pytest.raises(ValueError, match="no observation"):
            stream.read(1.)
        stream.tick(1.)
        first = stream.read(1.)
        np.testing.assert_array_equal(first[0].rgb, capture_simulation(editor)[0].rgb)
        stream.tick(1.05)
        assert stream.read(1.05)[0].captured_s == 1.
        with pytest.raises(ValueError, match="stale"):
            stream.read(1.2)
        stream.tick(1.2)
        assert stream.read(1.2, ("oblique",))[0].captured_s == 1.2
        with pytest.raises(ValueError, match="out-of-order"):
            stream.frames.publish(first, now_s=1.)
        stream.tick(.1)
        assert stream.read(.1)[0].captured_s == .1


def test_camera_checkpoints_only_render_requested_views(monkeypatch):
    from simulation import cameras

    rendered = []
    render = cameras._render

    def record(*args, names, **kwargs):
        rendered.append(names)
        return render(*args, names=names, **kwargs)

    monkeypatch.setattr(cameras, "_render", record)
    with SimulationCameraStream(camera_editor(), names=("overhead",)) as stream:
        stream.tick(1.)
        (first,) = stream.read(1.)
        oblique, overhead = stream.checkpoint(1., ("oblique", "overhead"))
        assert overhead is first
        assert oblique.captured_s == overhead.captured_s == 1.
        assert stream.checkpoint(1.08, ("oblique",))[0].captured_s == 1.08
        stream.tick(1.15)
        assert stream.read(1.15)[0] is first
        stream.tick(1.19)
        assert stream.read(1.19)[0].captured_s == 1.19
        assert rendered == [("overhead",), ("oblique",), ("oblique",), ("overhead",)]


def test_independent_camera_producers_must_agree_in_time():
    first, second = capture_simulation(camera_editor())
    stream = FrameStream(("overhead", "oblique"))
    stream.submit(replace(first, captured_s=1.), now_s=1.)
    with pytest.raises(ValueError, match="no observation"):
        stream.read(now_s=1.)
    stream.submit(replace(second, captured_s=1.05), now_s=1.05)
    with pytest.raises(ValueError, match="out of sync"):
        stream.read(now_s=1.05)
    stream.submit(replace(first, captured_s=1.06), now_s=1.06)
    assert [frame.captured_s for frame in stream.read(now_s=1.06)] == [1.06, 1.05]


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


def test_replica_tracker_keeps_color_identity_when_paths_cross():
    tracker = PoseTracker(track_colors=True)
    brick = Brick(0, 0, 0, 0)
    red = Estimate(0, brick, np.zeros(3), 0., 0.)
    blue = replace(red, color=1, position=np.array([.01, 0., 0.]))
    tracker.update([red, blue], .1)
    crossed = tracker.update([replace(blue, position=red.position),
                              replace(red, position=blue.position)], .2)
    assert [track.id for track in crossed] == [1, 0]


def test_single_brick_with_visual_pickup_alignment_and_replica_check():
    trial = run(Target((Brick(0, 0, 0, 90),)), visual_pickup=True, visual_align=True)
    assert trial.phase == "verified"
    assert trial.visual_final_align
    assert trial.visual_plate_interface
    assert trial.visual_interface.names == tuple(SIDE_LENSES)
    assert trial.sim.model.camera("alignment-low").id >= 0
    assert trial.visual_check.confirmed == 1
    assert trial.error_mm <= .5 and trial.angle_deg <= 1
    trial.reset()
    # Survey a brick displaced from its calibrated supply fixture.
    position = np.array([.214, .064, .0001])
    trial.sim.data.joint(trial.names[0]).qpos[:3] = position
    mujoco.mj_forward(trial.sim.model, trial.sim.data)
    observed = recovery_pose(trial, 0, None)
    assert np.linalg.norm(observed[:3]-position) < .0005


def test_existing_viewer_command_defaults_to_the_wrist_pair(tmp_path, monkeypatch):
    import sys

    from simulation import vision_assembly

    target = tmp_path / "target.json"
    target.write_text(Target((Brick(0, 0, 0, 90),)).dumps(), encoding="utf8")
    builds = []

    def record_build(*args, **options):
        builds.append(options)
        return SimpleNamespace(error_mm=0., angle_deg=0.)

    monkeypatch.setattr(vision_assembly, "build_replica", record_build)
    monkeypatch.setattr(sys, "argv", ["vision_assembly", "--target", str(target), "--viewer",
                                     "--visual-pickup", "--visual-align", "--wrist-align"])
    vision_assembly.main()
    assert len(builds) == 1
    assert builds[0]["viewer"]
    assert builds[0]["wrist_pair"]


def test_pickup_recaptures_after_a_transient_camera_failure():
    attempts = []

    def pickup(_trial, slot, guess, yaw):
        attempts.append(slot)
        if len(attempts) == 1:
            raise Fault(Issue.VISION, "Obscured pickup")
        return np.r_[guess, yaw]

    trial = Assembly.__new__(Assembly)
    trial.visual_pickup = pickup
    trial.recovery = SimpleNamespace(record=lambda *_: None)
    trial.advance = lambda _: iter(["wait"])
    steps = trial.observe_stock(0, [0.2, 0.05, 0.], 90)
    assert next(steps) == "wait"
    with pytest.raises(StopIteration) as result:
        next(steps)
    assert attempts == [0, 0]
    np.testing.assert_allclose(result.value.value, [.2, .05, 0., 90.])


@pytest.mark.parametrize("yaw", [0, 90])
def test_stacked_support_needs_body_edges_from_multiple_views(yaw):
    editor = camera_editor(third=True)
    for _ in range(2):
        editor.add()
        editor.move(0, 0, yaw//90)
        editor.release()
    for color, index in enumerate(editor.placed):
        editor.model.geom_rgba[editor.visuals[index], :3] = .08 + .70*PALETTE[color]

    frames = capture_simulation(editor, names=("overhead", "oblique", "opposite"))
    views = [(view.camera, color_labels(view.rgb) == 0) for view in frames]
    assert 0 not in boxes(frames[0].rgb)
    seed = np.array([.3, -.2, .15, yaw+.5])
    pose = fit_body_edges(views, seed, tolerance_mm=.5, tolerance_deg=1.)
    assert np.linalg.norm(pose[:3]) < .5
    assert abs(pose[3]-yaw) < 1.
    with pytest.raises(ValueError, match="Too few cameras"):
        fit_body_edges(views[:2], seed, tolerance_mm=.5, tolerance_deg=1.)


@pytest.mark.parametrize("yaw", [0, 90])
@pytest.mark.parametrize("pitch, roll", [(0., 0.), (-1.5, 1.4)])
def test_settled_rgb_pose_resolves_pitch_and_roll(yaw, pitch, roll):
    origin = np.r_[DEST, HEIGHT]
    specs = camera_specs(origin, third=True) + [
        camera_spec("low", origin + [-.15, -.05, .04], origin + [0., 0., .016])
    ]
    trial = Assembly(((0, 0, 0, yaw),), cameras=specs)
    color_parts(trial)
    data = trial.sim.data
    angles = [yaw, pitch, roll]
    offset = np.array([.17, -.11, .4])
    data.joint("part0").qpos[:] = np.r_[origin+offset*.001,
                                       np.roll(Rotation.from_euler("ZYX", angles, degrees=True).as_quat(), 1)]
    mujoco.mj_forward(trial.sim.model, data)
    frames = capture_simulation(trial.sim, names=tuple(spec["name"] for spec in specs))
    views = [(view.camera, color_labels(view.rgb) == 0) for view in frames]
    seed = np.array([0., 0., .4, yaw])
    pose, rms = fit_settled_pose(views, seed)
    assert len(rms) >= 2
    np.testing.assert_allclose(pose[:3], offset, atol=.25)
    np.testing.assert_allclose(pose[3:], angles, atol=.6)
    with pytest.raises(ValueError, match="Too few cameras"):
        fit_settled_pose(views[:1], seed)


def test_pnp_associates_brick_corners_from_calibrated_rgb():
    pytest.importorskip("cv2")
    from perception.calibration import fit_brick_corners

    origin = np.r_[DEST, HEIGHT]
    specs = camera_specs(origin, third=True) + [
        camera_spec("side", origin + [.10, .012, .044], origin + [0., 0., .012])
    ]
    trial = Assembly(((0, 0, 0, 90),), cameras=specs)
    color_parts(trial)
    position = np.array([.00023, -.00013, .0003])
    axes = Rotation.from_euler("ZYX", [90, 1.6, -1.1], degrees=True)
    trial.sim.data.joint("part0").qpos[:] = np.r_[origin+position, np.roll(axes.as_quat(), 1)]
    mujoco.mj_forward(trial.sim.model, trial.sim.data)
    frames = capture_simulation(trial.sim, names=tuple(spec["name"] for spec in specs))
    views = [(view.camera, color_labels(view.rgb) == 0) for view in frames]
    observed, matrix, rms, covariance = fit_brick_corners(views, np.r_[0., 0., .0003, 90., 0., 0.])
    assert np.linalg.norm(observed-position) < .0003 and rms < 1.5
    assert (axes.inv()*Rotation.from_matrix(matrix)).magnitude() < np.deg2rad(1.)
    uncertain = [(replace(camera, projection_sigma_px=1.), mask) for camera, mask in views]
    _, _, _, larger_covariance = fit_brick_corners(uncertain, np.r_[0., 0., .0003, 90., 0., 0.])
    assert np.trace(larger_covariance[:3, :3]) > np.trace(covariance[:3, :3])
    with pytest.raises(ValueError, match="Too few views"):
        fit_brick_corners(views[:1], np.r_[0., 0., .0003, 90., 0., 0.])


def test_detached_recovery_rejects_motion_between_rgb_captures():
    trial = Assembly.__new__(Assembly)
    first = np.array([.2, .05, 0., 179.5])
    trial.advance = lambda _: iter(["wait"])
    trial.visual_recovery = lambda _, slot, prior: first if prior is None else np.array([.2, .05, 0., .2])
    survey = trial.observe_detached(0)
    assert next(survey) == "wait"
    with pytest.raises(StopIteration) as done:
        next(survey)
    assert done.value.value[-1] == .2

    trial.visual_recovery = lambda _, slot, prior: first if prior is None else first + [.001, 0., 0., 0.]
    with pytest.raises(Fault, match="moved between RGB recovery captures"):
        list(trial.observe_detached(0))


def test_persistent_alignment_dropout_stages_and_repicks(monkeypatch):
    observe = Assembly.placement_observation

    def injected_dropout(trial, *args, **kwargs):
        if trial.phase == "correct" and not trial.recovered_pickups:
            raise Fault(Issue.VISION, "Injected alignment dropout")
        return observe(trial, *args, **kwargs)

    monkeypatch.setattr(Assembly, "placement_observation", injected_dropout)
    trial = run(Target((Brick(0, 0, 0, 0),)), visual_pickup=True, visual_align=True,
                pose_fit="contour")
    assert trial.phase == "verified" and trial.recovered_pickups
    assert trial.peak_press <= 4.
    assert [event.action for event in trial.recovery.events[:3]] == [
        "hold the brick and recapture alignment", "hold the brick and recapture alignment",
        "return to stock and re-pick from RGB"
    ]


def test_tilt_guard_requires_two_fresh_corroborating_captures(monkeypatch):
    from simulation import vision_assembly

    brick = Brick(0, 0, 0, 0)
    pose = Estimate(0, brick, np.zeros(3), 0., 0.)
    target = Target((brick,))
    editor = camera_editor()
    data = SimpleNamespace(time=1.)
    sim = SimpleNamespace(data=data)
    trial = SimpleNamespace(sim=sim, instructions=[(0, 0, 0, 0)],
                            tolerance=SimpleNamespace(mm=.5, degrees=1.))
    monitor = VisualCheck(guard_tilt=True, capture_views=lambda _: tuple(
        replace(frame, captured_s=data.time) for frame in capture_simulation(editor)))
    monkeypatch.setattr(vision_assembly, "recover", lambda _: (target, (pose,)))

    def advance(seconds):
        data.time += seconds
        yield None

    asks = []

    def record(*_):
        asks.append(data.time)
        return {"bricks": [{"brick": 1, "rgb_tilt_deg": 1.7, "corner_fit": {"tilt_deg": 1.5}}]}

    trial.advance = advance
    monitor.record_tilt = record
    with pytest.raises(Fault, match="excessive settled tilt on brick 1"):
        list(monitor(trial, 1))
    assert asks == [1., 1.05]
    assert monitor.confirmed == 0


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

    def alternate(sim, *, names=("overhead", "oblique")):
        if "oblique" in names:
            raise ValueError("Oblique camera unavailable")
        return capture_simulation(sim, names=names)

    monitor = VisualCheck(capture_views=alternate, alternate=True)
    list(monitor(trial, 1))
    assert monitor.confirmed == 1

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


def test_held_pose_pair_fallback_withholds_conflicting_views(monkeypatch):
    from perception import layout

    frames = capture_simulation(camera_editor(third=True), names=("overhead", "oblique", "opposite"))
    seed = np.array([0., 0., .02, 90.])
    fits = {("oblique", "opposite"): seed + [.0002, 0., 0., .1]}

    def locate(views, *_args, **_kwargs):
        try:
            return fits[tuple(view.camera.name for view in views)]
        except KeyError as exc:
            raise ValueError("Occluded") from exc

    monkeypatch.setattr(layout, "locate_color", locate)
    np.testing.assert_allclose(layout.locate_color_from_pairs(frames, 0, seed),
                               fits["oblique", "opposite"])
    fits["overhead", "oblique"] = seed + [-.001, 0., 0., .2]
    with pytest.raises(ValueError, match="No consistent nearby"):
        layout.locate_color_from_pairs(frames, 0, seed)


def test_contact_guided_seating_unloads_and_retries_touching_bricks():
    from robotics.assembly import MAX_PRESS
    from robotics.recovery import Issue

    target = Target((Brick(1, 2, 0, 0), Brick(1, 0, 0, 0)))
    trial = run(target, visual_pickup=True, visual_align=True, held_camera_rig="standard")
    assert trial.phase == "verified"
    assert trial.peak_press <= MAX_PRESS
    assert any(event.issue == Issue.CONNECTION and "unload" in event.action
               for event in trial.recovery.events)


def test_camera_build_seats_end_gripped_brick_beside_a_neighbor():
    from robotics.assembly import MAX_PRESS

    target = Target((Brick(-3, 0, 0, 90), Brick(-2, -3, 0, 0), Brick(-3, -2, 1, 90)))
    trial = run(target, visual_pickup=True, visual_align=True, pose_fit="contour")
    assert trial.grips[1] == "length"
    assert trial.completed == 3 and trial.phase == "verified"
    assert trial.peak_press <= MAX_PRESS


@pytest.mark.parametrize(
    "normal, goal, load, other, duration, stops, may_retry",
    [
        ([1., 0., 0.], [0., .001], .07, 1, .0, False, False),
        ([1., 0., 0.], [.001, 0.], .07, 1, .0, False, False),
        ([1., 0., 0.], [-.001, 0.], .07, 1, .0, True, True),
        ([1., 0., 0.], [0., .001], .07, 1, .03, True, True),
        ([1., 0., 0.], [0., .001], .5, 1, .0, True, False),
        ([0., 0., 1.], [0., .001], .07, 1, .0, True, False),
        ([1., 0., 0.], [0., .001], .07, 3, .0, True, False),
    ],
)
def test_light_placement_contact_distinguishes_brush_from_obstruction(
        monkeypatch, normal, goal, load, other, duration, stops, may_retry):
    class Contacts(list):
        geom = np.array([[0, 1]])

    contact = SimpleNamespace(frame=np.r_[normal, np.zeros(6)], dist=-.00001)
    data = SimpleNamespace(contact=Contacts([contact]), time=duration)
    model = SimpleNamespace(geom_bodyid=np.array([other, 2]),
                            body=lambda _: SimpleNamespace(id=1))
    trial = Assembly.__new__(Assembly)
    trial.sim = SimpleNamespace(data=data, model=model)
    trial.kin = SimpleNamespace(forward=lambda *_: np.eye(4))
    trial.robot = SimpleNamespace(positions=np.zeros(6))
    trial.allowed = np.zeros((4, 4), dtype=bool)
    trial.names, trial.completed, trial.active = ("placed", "held"), 1, 2
    trial.correction_goal, trial.brush_started = np.asarray(goal), 0.
    trial.blocked_correction = None

    def measure(_model, _data, _index, force):
        force[:] = [load, 0, 0, 0, 0, 0]

    monkeypatch.setattr(mujoco, "mj_contactForce", measure)
    assert trial.unexpected() == stops
    assert (trial.blocked_correction is not None) == may_retry
