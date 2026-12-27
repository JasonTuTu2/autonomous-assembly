"""Decide whether a placed prefix is stable using two camera observations."""
import numpy as np

from planning.sequence import dependencies
from planning.structure import HEIGHT, PITCH, yaw_matrix
from robotics.recovery import Fault, Issue
from robotics.verification import Result


def orientation_error(first, second):
    relative = first.T @ second
    cosine = max((np.trace(relative @ yaw_matrix(yaw))-1)/2 for yaw in (0, 180))
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))))


def surface_at(pose, xy, offset=0.):
    normal = pose[:3, 2]
    return pose[2, 3] + (offset-normal[:2] @ (xy-pose[:2, 3]))/normal[2]


def verify_visual_placement(target, first, second, tolerance):
    """Snapshots are (capture time, {Brick: plate-relative 4×4 pose})."""
    previous_s, previous = first
    captured_s, poses = second
    if not (np.isfinite([previous_s, captured_s]).all() and captured_s > previous_s):
        raise Fault(Issue.VISION, "Placement needs two fresh camera captures")
    if poses.keys() != set(target.bricks) or previous.keys() != poses.keys():
        raise Fault(Issue.VISION, "Camera observations disagree on the placed prefix")
    if any(pose.shape != (4, 4) or not np.isfinite(pose).all()
           for snapshot in (previous, poses) for pose in snapshot.values()):
        raise Fault(Issue.VISION, "Placement camera pose is invalid")

    distances, horizontal, angles = [], [], []
    for brick, supports in dependencies(target).items():
        goal = brick.world_pose(np.eye(4))
        for snapshot in (previous, poses):
            pose = snapshot[brick]
            delta = (pose[:3, 3]-goal[:3, 3])*1000
            angle = orientation_error(goal[:3, :3], pose[:3, :3])
            distance = float(np.linalg.norm(delta))
            if distance > tolerance.mm or angle > tolerance.degrees:
                raise Fault(Issue.VISION, f"Brick at ({brick.x}, {brick.y}), layer {brick.layer}, "
                            f"is outside camera pose tolerance ({distance:.3f} mm, {angle:.3f} deg)")
            distances.append(distance)
            horizontal.append(float(np.linalg.norm(delta[:2])))
            angles.append(angle)
            for support in supports or (None,):
                # Test the gap at each mating stud; a center-height check alone misses a high corner.
                studs = brick.footprint if support is None else brick.footprint & support.footprint
                for x, y in studs:
                    xy = (np.array([x, y])+.5)*PITCH
                    bottom = surface_at(pose, xy, -HEIGHT)
                    top = -HEIGHT if support is None else surface_at(snapshot[support], xy)
                    if abs(bottom-top) > .00045:
                        raise Fault(Issue.VISION, f"Camera observes a seating gap at ({brick.x}, {brick.y})")
        earlier, current = previous[brick], poses[brick]
        if (np.linalg.norm(current[:3, 3]-earlier[:3, 3]) > .0003
                or orientation_error(earlier[:3, :3], current[:3, :3]) > .65):
            raise Fault(Issue.VISION, "A brick moved between the release observations")
    return Result(max(distances), max(horizontal), max(angles), "")
