import json

import mujoco
import numpy as np
import pytest

from planning.structure import Brick, Target
from robotics.assembly import Assembly, DEST, HEIGHT, MAX_PRESS
from robotics.recovery import Fault, Issue, RetryLimit
from robotics.verification import inspect
from simulation import vision_assembly
from simulation.cameras import camera_spec, camera_specs, overhead_backup_specs
from simulation.connections import Clutch


SINGLE = Target((Brick(0, 0, 0, 0),))


def camera_build(target=SINGLE, **options):
    return vision_assembly.run(target, visual_pickup=True, visual_align=True,
                               pose_fit="contour", **options)


def test_alignment_recovery_recaptures_after_staging_camera_failure(monkeypatch):
    observe = Assembly.placement_observation
    detached = vision_assembly.recovery_pose
    lost_recovery_view = False

    def obscured(trial, *args, **kwargs):
        if trial.phase == "correct" and not trial.recovered_pickups:
            raise Fault(Issue.VISION, "Held brick obscured")
        return observe(trial, *args, **kwargs)

    def failed_capture(trial, slot, prior, **kwargs):
        nonlocal lost_recovery_view
        if prior is None and not lost_recovery_view:
            lost_recovery_view = True
            raise Fault(Issue.VISION, "First staged-stock capture missing")
        return detached(trial, slot, prior, **kwargs)

    monkeypatch.setattr(Assembly, "placement_observation", obscured)
    monkeypatch.setattr(vision_assembly, "recovery_pose", failed_capture)
    trial = camera_build()
    assert trial.phase == "verified" and trial.completed == 1 and trial.peak_press < MAX_PRESS
    assert lost_recovery_view and trial.recovered_pickups
    actions = [event.action for event in trial.recovery.events]
    assert "return to stock and re-pick from RGB" in actions
    assert "clear the supply view and recapture detached stock" in actions


def test_final_alignment_recovers_from_a_disagreeing_close_observation(monkeypatch):
    original = Assembly.placement_observation
    injected = False

    def biased(trial, index, guess, *args, **kwargs):
        nonlocal injected
        observed = original(trial, index, guess, *args, **kwargs)
        if not injected and trial.phase == "align" and guess[2] < .0124:
            injected = True
            return observed + [.001, 0., 0.]
        return observed

    monkeypatch.setattr(Assembly, "placement_observation", biased)
    trial = camera_build()
    assert injected and trial.phase == "verified" and trial.peak_press < MAX_PRESS
    assert any(event.action == "lift to a screened view and recapture final alignment"
               for event in trial.recovery.events)
    assert not trial.recovered_pickups


def test_flat_t_end_grip_clears_the_plate_during_alignment():
    target = Target((Brick(0, 0, 0, 0), Brick(3, 0, 0, 90)))
    trial = camera_build(target)
    assert trial.grips[1] == "length"
    assert trial.phase == "verified" and trial.completed == 2
    assert trial.peak_press < MAX_PRESS


def test_corner_stack_seats_its_base_with_the_planned_grip():
    target = Target((Brick(-3, -2, 0, 90), Brick(-3, -2, 1, 90)))
    trial = camera_build(target)
    assert trial.phase == "verified" and trial.completed == 2
    assert trial.grips[0] == "width"
    assert all(event.brick != 1 or event.issue != Issue.CONNECTION for event in trial.recovery.events)
    assert trial.peak_press < MAX_PRESS


def test_touching_edge_bricks_align_and_seat_with_the_planned_grips():
    target = Target((Brick(2, 1, 0, 0), Brick(2, 3, 0, 0)))
    trial = camera_build(target)
    assert trial.phase == "verified" and trial.completed == 2
    assert trial.grips == ("width", "length")
    assert trial.peak_press < MAX_PRESS


def test_mirrored_edge_seam_remains_connected_after_release():
    target = Target((Brick(-2, -3, 0, 0), Brick(-2, -1, 0, 0)))
    trial = camera_build(target)
    assert trial.phase == "verified" and trial.completed == 2
    assert trial.grips == ("width", "length")
    assert trial.peak_press < MAX_PRESS


def test_bridge_support_can_retry_seating_after_hover_alignment():
    target = Target((Brick(-2, 0, 0, 90), Brick(2, 0, 0, 90), Brick(0, 0, 1, 0)))
    trial = camera_build(target)
    assert trial.phase == "verified" and trial.completed == 3
    assert trial.peak_press < MAX_PRESS
    second_support = [event for event in trial.recovery.events if event.brick == 2]
    assert sum(event.issue == Issue.ALIGN for event in second_support) == 2
    assert any(event.issue == Issue.CONNECTION and "unload" in event.action
               for event in second_support)


def test_bad_stock_uses_a_spare_and_verifies_the_substitute(monkeypatch):
    place = Assembly.place
    recover = vision_assembly.recovery_pose
    injected = False
    dropped_view = False

    def unavailable(trial, index):
        nonlocal injected
        if not injected:
            joint = trial.sim.data.joint("part0")
            joint.qpos[1] = .15
            mujoco.mj_forward(trial.sim.model, trial.sim.data)
            injected = True
        yield from place(trial, index)

    def missing_camera(trial, index, prior, *, capture_views):
        def capture(sim, *, names):
            nonlocal dropped_view
            if "overhead" in names:
                dropped_view = True
                raise ValueError("Overhead camera disconnected")
            return capture_views(sim, names=names)
        return recover(trial, index, prior, capture_views=capture)

    monkeypatch.setattr(Assembly, "place", unavailable)
    monkeypatch.setattr(vision_assembly, "recovery_pose", missing_camera)
    trial = camera_build(spare_stock=True)
    assert trial.phase == "verified" and trial.names == ("part1",)
    assert trial.parts == {trial.sim.model.body("part1").id}
    assert not trial.links.connected(trial.plate, trial.sim.model.body("part0").id)
    assert dropped_view
    assert any(event.action == "pick a screened spare brick" for event in trial.recovery.events)


def test_connected_placement_with_camera_dropout_is_verified_in_place(monkeypatch):
    visual_check = vision_assembly.VisualCheck.__call__
    failure = []

    def missed_frame(check, trial, count):
        if not failure:
            assert trial.pending_release == 0 and trial.links.connected(trial.plate, trial.active)
            failure.append(trial.sim.data.body(trial.active).xpos.copy())
            raise Fault(Issue.VISION, "The release checkpoint lost its camera views")
        yield from visual_check(check, trial, count)

    monkeypatch.setattr(vision_assembly.VisualCheck, "__call__", missed_frame)
    trial = camera_build()
    assert trial.phase == "verified" and len(failure) == 1
    np.testing.assert_allclose(trial.sim.data.body(trial.names[0]).xpos, failure[0], atol=.0001)
    assert [event.action for event in trial.recovery.events] == [
        "retreat and verify the connected brick in place",
    ]


def test_loose_brick_still_on_studs_is_pressed_again(monkeypatch):
    visual_check = vision_assembly.VisualCheck.__call__
    lost_connection = False

    def loose(check, trial, count):
        nonlocal lost_connection
        if trial.pending_release == 0 and not lost_connection:
            lost_connection = True
            edge = next(iter(trial.links.held))
            trial.sim.data.eq_active[edge] = False
            del trial.links.held[edge]
            raise Fault(Issue.CONNECTION, "Released brick lost its connection")
        yield from visual_check(check, trial, count)

    monkeypatch.setattr(vision_assembly.VisualCheck, "__call__", loose)
    trial = camera_build()
    assert lost_connection and trial.phase == "verified" and trial.peak_press < MAX_PRESS
    assert any(event.action == "repeat the screened press on the seated loose brick"
               for event in trial.recovery.events)


def test_guarded_press_backs_off_and_seats_after_delayed_engagement(monkeypatch):
    line = Assembly.line
    saw_backoff = False

    def obstructed(trial, phase, *args, **kwargs):
        nonlocal saw_backoff
        if trial.visual_pose is not None:
            if phase == "seat" and not saw_backoff:
                trial.links.settings = Clutch(press=10.)
            if phase == "seat unload":
                saw_backoff = True
                trial.links.settings = Clutch()
        yield from line(trial, phase, *args, **kwargs)

    monkeypatch.setattr(Assembly, "line", obstructed)
    trial = camera_build()
    assert saw_backoff and trial.phase == "verified"
    assert .5 < trial.peak_press < MAX_PRESS
    assert any("unload" in event.action for event in trial.recovery.events)


def test_overload_never_offers_resume():
    trial = Assembly(adaptive_recovery=True)
    trial.sim.paused = False
    trial.links.settings = Clutch(press=10.)
    trial.recovery_prompt = lambda _: pytest.fail("The 4 N overload offered a resume")
    with pytest.raises(Fault, match="insertion overload"):
        list(trial.run())
    assert trial.recovery.terminal and trial.sim.paused
    assert trial.peak_press > MAX_PRESS and trial.completed == 0


def test_load_guard_stops_driving_before_overload(monkeypatch):
    trial = Assembly()
    trial.sim.paused = False
    trial.select_part(0)
    trial.phase = "seat"
    update = trial.links.update

    def measured_load(data):
        update(data)
        trial.links.pressure[frozenset({trial.plate, trial.active})] = 3.25

    monkeypatch.setattr(trial.links, "update", measured_load)
    trial.robot.move([.02, 0, 0, 0, 0, 0])
    list(trial.advance(guarded_seat=True))
    assert trial.sim.data.time == pytest.approx(.0005)
    assert not trial.robot.busy and not trial.recovery.terminal
    assert trial.peak_press == pytest.approx(3.25)


def tilted_fixture():
    origin = np.r_[DEST, HEIGHT]
    survey = overhead_backup_specs(origin)
    extra = [camera_spec("replica-alt", origin+[.13, .105, .14], origin),
             camera_spec("replica-low", origin+[-.15, -.05, .04], origin+[0, 0, .016])]
    monitor = vision_assembly.VisualCheck(alternate=True, survey_views=tuple(c["name"] for c in survey))
    trial = Assembly([(0, 0, 0, 0)], target=SINGLE, adaptive_recovery=True,
                     visual_repair=monitor.repair_pose, visual_check=monitor,
                     cameras=[*camera_specs(origin), *extra, *survey])
    vision_assembly.color_parts(trial)
    trial.sim.paused = False
    trial.completed = 1
    model, data = trial.sim.model, trial.sim.data
    pose = np.r_[DEST, HEIGHT+.00036]
    half = np.deg2rad(.7)
    quaternion = [np.cos(half), 0, np.sin(half), 0]
    data.joint("part0").qpos[:] = [*pose, *quaternion]
    mujoco.mj_forward(model, data)
    edge = next(iter(trial.links.pairs))
    model.eq_data[edge, 3:10] = [*(pose-data.body("plate").xpos), *quaternion]
    data.eq_active[edge] = True
    trial.links.held[edge] = 8
    list(trial.advance(.15))
    return trial


def test_rgb_high_side_press_levels_an_engaged_brick():
    trial = tilted_fixture()
    assert inspect(trial).degrees > 1.
    seen = trial.visual_repair(trial, 0)
    points, rise = trial.high_studs(seen)
    assert rise > .0004 and np.all(points[:, 0] < seen[0, 3])
    list(trial.run())
    assert trial.phase == "verified"
    assert .05 < trial.level_load <= trial.peak_press < MAX_PRESS
    assert trial.angle_deg < 1.
    assert any("press the RGB high side" in event.action for event in trial.recovery.events)
    assert not trial.recovered_pickups


def test_high_side_press_withholds_when_fresh_rgb_changes_direction():
    trial = tilted_fixture()
    first = trial.visual_repair(trial, 0)
    opposite = first.copy()
    opposite[:3, :3] = first[:3, :3].T
    trial.visual_repair = lambda *_: opposite
    list(trial.level_exposed(Fault(Issue.DISTURBED, "Tilted brick"), first, 0, 1, 0))
    assert trial.level_load == 0.
    assert trial.recovery.events[-1].action == "high side withheld because the RGB fits disagree"


def test_high_side_press_halts_on_fingertip_overload(monkeypatch):
    trial = Assembly()
    trial.sim.paused = False
    trial.select_part(0)
    trial.phase = "level press"
    monkeypatch.setattr(trial, "fingertip_contact", lambda: (4.1, .001))
    with pytest.raises(Fault, match="insertion overload"):
        list(trial.advance(guarded_seat=True))
    assert trial.sim.data.time == pytest.approx(.0005)
    assert trial.peak_press == pytest.approx(4.1)


def test_replan_executes_an_available_placement_after_rejected_motion(monkeypatch):
    trial = Assembly([(0, 0, 0, 0), (0, 3, 0, 0)], adaptive_recovery=True)
    trial.sim.paused = False
    place = Assembly.place
    injected = False

    def blocked(assembly, index):
        nonlocal injected
        if not injected:
            assembly.phase = "approach"
            injected = True
            raise ValueError("Injected rejected path to initial destination")
        yield from place(assembly, index)

    monkeypatch.setattr(Assembly, "place", blocked)
    list(trial.run())
    assert trial.phase == "verified" and trial.completed == 2
    assert trial.instructions[0] == (0, 3, 0, 0)
    assert any(event.action == "use a screened new order for the remaining placements"
               for event in trial.recovery.events)


def test_screened_alternate_grip_completes_the_same_target():
    trial = Assembly([(0, 0, 0, 90)], adaptive_recovery=True)
    trial.sim.paused = False
    observation = np.r_[trial.supply[0], 0., 90.]
    assert trial.try_alternate_grip(Fault(Issue.ALIGN, "Original grip missed alignment"), observation)
    assert trial.grips == ("length",)
    list(trial.run())
    assert trial.phase == "verified" and trial.peak_press < MAX_PRESS


@pytest.mark.parametrize("fault", [Fault(Issue.TIMEOUT, "Injected timeout"),
                                    RetryLimit(Issue.GRASP, "Injected retry exhaustion")])
def test_pause_restocks_and_resumes_with_connected_prefix(tmp_path, fault):
    checkpoint = tmp_path / "recovery-checkpoint.json"
    trial = Assembly([(0, 0, 0), (0, 0, 1)], adaptive_recovery=True,
                     checkpoint_path=checkpoint)
    trial.sim.paused = False
    place = trial.place
    evidence = []
    injected = False

    def failed_attempt(index):
        nonlocal injected
        if index == 1 and not injected:
            injected = True
            trial.phase = "approach"
            trial.sim.data.joint("part1").qpos[1] = .15
            mujoco.mj_forward(trial.sim.model, trial.sim.data)
            raise fault
        yield from place(index)

    def intervene(reason):
        assert reason.issue == fault.issue and trial.sim.paused
        assert trial.links.connected(trial.plate, trial.sim.model.body("part0").id)
        assert json.loads(checkpoint.read_text(encoding="utf8"))["verified_prefix"] == [[0, 0, 0, 90]]
        evidence.append(trial.sim.data.joint("part0").qpos.copy())
        assert trial.operator_restock()
        np.testing.assert_equal(trial.sim.data.joint("part0").qpos, evidence[-1])
        return True

    trial.place = failed_attempt
    trial.recovery_prompt = intervene
    list(trial.run())
    assert trial.phase == "verified" and trial.completed == 2 and len(evidence) == 1
    assert trial.peak_press < MAX_PRESS


def test_exposed_connected_brick_can_be_restocked_after_screen_refuses():
    trial = Assembly([(-3, 0, 0, 90), (3, 0, 0, 90)], adaptive_recovery=True)
    trial.sim.paused = False
    original = trial.visual_check
    displaced = False
    stable_part = []

    def verify(assembly, count):
        nonlocal displaced
        if count == 2 and not displaced:
            displaced = True
            body = assembly.sim.model.body("part0").id
            weld = next(edge for edge, pair in assembly.links.pairs.items() if pair == (assembly.plate, body))
            shifted = DEST[0]-.024-.00072
            assembly.sim.data.joint("part0").qpos[0] = shifted
            assembly.sim.model.eq_data[weld, 3] = shifted-assembly.sim.data.body("plate").xpos[0]
            mujoco.mj_forward(assembly.sim.model, assembly.sim.data)
            raise Fault(Issue.DISTURBED, "An earlier connected brick shifted")
        if original is not None:
            yield from original(assembly, count)

    def repair_observation(*_):
        raise Fault(Issue.VISION, "A safe re-grasp observation is unavailable")

    def obstructed_camera_clearance():
        yield from ()
        return False

    def intervene(_):
        assert trial.links.connected(trial.plate, trial.sim.model.body("part0").id)
        stable_part.append(trial.sim.data.joint("part1").qpos.copy())
        assert trial.operator_restock()
        np.testing.assert_equal(trial.sim.data.joint("part1").qpos, stable_part[-1])
        return True

    trial.visual_check = verify
    trial.visual_repair = repair_observation
    trial.park_for_view = obstructed_camera_clearance
    trial.recovery_prompt = intervene
    list(trial.run())
    assert trial.phase == "verified" and displaced and len(stable_part) == 1
    assert trial.names == ("part1", "part0")
    assert np.linalg.norm(trial.sim.data.body("part0").xpos-[DEST[0]-.024, DEST[1], HEIGHT]) < .0005
