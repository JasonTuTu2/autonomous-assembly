"""Independent target matching and live, bounded repair scenarios."""
import numpy as np
import pytest

from planning.structure import Brick, Target, yaw_matrix
from robotics.assembly import Assembly
from simulation.repair_demo import obstacle_scene, tower_scene, scattered_checkpoint
from robotics.recovery import Fault, Issue
from robotics.verification import Tolerance, compare


def test_identity_symmetry_topology_tolerances():
    lower, upper = Brick(1, 0, 0, 90), Brick(1, 0, 1, 90)
    target = Target((upper, lower))
    poses = {23: upper.world_pose(np.eye(4)), 91: lower.world_pose(np.eye(4))}
    poses[23][:3,:3] = yaw_matrix(270)
    edges = [(None, 91, 8), (23, 91, 8)]
    assert not compare(target, poses, edges).reason
    assert "Disconnected" in compare(target, poses, edges[:1]).reason
    assert "support" in compare(target, poses, [(None, 23, 8), edges[1]]).reason
    assert "stud" in compare(target, poses, [edges[0], (23, 91, 4)]).reason
    poses[23][1, 3] += .0006
    assert compare(target, poses, edges).reason
    assert not compare(target, poses, edges, Tolerance(.7, 1.)).reason
    poses[23][:3,:3] = yaw_matrix(272)
    assert compare(target, poses, edges, Tolerance(.7, 1.)).reason
    with pytest.raises(Fault, match="count"):
        compare(target, {}, [])
    with pytest.raises(ValueError):
        Tolerance(-1, np.nan)


def test_static_obstacle_stays_in_place():
    trial = obstacle_scene()
    before = trial.sim.model.geom_pos.copy()
    trial.sim.paused = False
    for _ in trial.run():
        pass
    assert trial.phase == "verified"
    assert [e.issue for e in trial.recovery.events] == [Issue.COLLISION]
    np.testing.assert_array_equal(trial.sim.model.geom_pos, before)


def test_reconstruct_scattered_tower():
    # Initialize a post-collapse checkpoint. The planner thinks the tower
    # was complete. Both real free bodies have fallen away from the plate.
    trial = tower_scene()
    scattered_checkpoint(trial)
    trial.sim.paused = False
    lifted = set()
    for _ in trial.run():
        if trial.phase == "transfer":
            lifted.add(trial.active)
    assert lifted == trial.parts
    assert trial.phase == "verified" and trial.completed == 2
    assert trial.recovery.events[0].issue == Issue.DISTURBED
    assert not trial.result.reason


def test_spinning_drop():
    from simulation.drop_demo import drop_demo
    trial = Assembly()
    trial.sim.paused = False
    landed = None
    for _ in drop_demo(trial, spin=True):
        if trial.phase == "retreat":
            rot = trial.sim.data.body("part0").xmat
            landed = np.rad2deg(np.arctan2(rot[3], rot[0]))
    assert landed is not None and abs(landed-90) > 45
    assert [e.issue for e in trial.recovery.events] == [Issue.DROP]
    assert trial.phase == "verified" and trial.angle_deg < 1


def test_link_breaks_after_retraction():
    trial = Assembly()
    trial.sim.paused = False
    broken = False
    for _ in trial.run():
        if trial.phase == "stability" and not broken:
            trial.sim.data.eq_active[:] = False
            broken = True
    assert broken and trial.phase == "verified"
    assert trial.sim.data.eq_active.any()
    assert [e.issue for e in trial.recovery.events] == [Issue.DISTURBED]


def test_crossed_support_clearance():
    target = Target((Brick(0, 0, 0, 0), Brick(0, 0, 1, 90)))
    trial = Assembly([(0, 0, 0, 0), (0, 0, 1, 90)], target=target)
    trial.sim.paused = False
    for _ in trial.run():
        pass
    assert trial.phase == "verified" and not trial.recovery.events
