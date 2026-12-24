"""Plan from camera observations and visually check a simulated replica."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from perception.camera import Frame, validate_pair
from perception.layout import (GRID_POSES, GRID_POINTS, PALETTE, bounds, locate_color,
                               locate_color_centre, recover)
from perception.tracking import PoseTracker
from planning.structure import Brick, Target
from robotics.assembly import Assembly, DEST, HEIGHT
from robotics.recovery import Fault, Issue
from simulation.cameras import camera_spec, camera_specs, capture, capture_simulation, robot_occlusions
from simulation.planning import structural_plan
from simulation.vision_demo import build_scene, save_images


def color_parts(trial):
    """Give the experimental RGB tracker distinguishable brick appearances."""
    model = trial.sim.model
    model.geom_matid[:] = -1
    model.geom_rgba[:, :3] = .24
    for index, name in enumerate(trial.names):
        visible = (model.geom_bodyid == model.body(name).id) & (model.geom_group == 2)
        model.geom_rgba[visible, :3] = .08 + .70 * PALETTE[index]


def plate_views(frames, max_layer=4):
    """Limit the check to the calibrated image region swept by the build area."""
    result = []
    for frame in frames:
        boxes = bounds(frame.camera, GRID_POINTS[GRID_POSES[:, 2] <= max_layer*HEIGHT])
        left, top = np.maximum(np.floor(boxes[:, :2].min(axis=0)).astype(int)-2, 0)
        right, bottom = np.ceil(boxes[:, 2:].max(axis=0)).astype(int)+3
        image = np.zeros_like(frame.rgb)
        image[top:bottom, left:right] = frame.rgb[top:bottom, left:right]
        result.append(Frame(frame.camera, image, frame.captured_s))
    return tuple(result)


class VisualCheck:
    def __init__(self, directory=None, capture_views=capture_simulation, alternate=False):
        self.directory = directory
        self.capture_views = capture_views
        self.alternate = alternate
        self.confirmed = 0
        self.tracker = PoseTracker()
        self.poses = {}

    def support_position(self, brick):
        if brick not in self.poses:
            raise Fault(Issue.VISION, "No accepted observation for a supporting brick")
        return self.poses[brick].position + [*DEST, HEIGHT]

    def __call__(self, trial, count):
        if trial.sim.data.time < self.tracker.last_s:
            self.tracker = PoseTracker()
            self.confirmed = 0
            self.poses.clear()
        expected = Target(tuple(Brick(*row) for row in trial.instructions[:count]))
        max_layer = max(brick.layer for brick in expected.bricks)
        needs_clearance = False
        for attempt in range(3):
            if attempt:
                if attempt == 2 and needs_clearance:
                    if (yield from trial.park_for_view()):
                        trial.recovery.record(trial, Fault(Issue.VISION, reason),
                                              "clear the view and recapture")
                yield from trial.advance(.05)
            needs_clearance = False
            try:
                frames = self.capture_views(trial.sim)
                validate_pair(frames, now_s=trial.sim.data.time)
                needs_clearance = True
                try:
                    observed, poses = recover(plate_views(frames, max_layer))
                except ValueError:
                    if not self.alternate:
                        raise
                    frames = capture_simulation(trial.sim, names=("overhead", "oblique", "replica-alt"))
                    validate_pair(frames, now_s=trial.sim.data.time)
                    alternates = []
                    for pair in combinations(plate_views(frames, max_layer), 2):
                        try:
                            alternates.append(recover(pair))
                        except ValueError:
                            continue
                    if not alternates or len({target for target, _ in alternates}) != 1:
                        raise ValueError("No agreeing pair of replica camera views") from None
                    observed, poses = alternates[0]
                needs_clearance = False
                if observed != expected:
                    raise ValueError("Observed layout disagrees with the placed prefix")
                for pose in poses:
                    goal = pose.brick.world_pose(np.eye(4))[:3, 3]
                    error = np.linalg.norm(pose.position-goal)*1000
                    yaw = abs((pose.yaw-pose.brick.yaw+90) % 180-90)
                    if error > trial.tolerance.mm or yaw > trial.tolerance.degrees:
                        raise ValueError(f"Observed pose exceeds tolerance ({error:.3f} mm, {yaw:.3f} deg)")
                tracks = self.tracker.update(poses, frames[0].captured_s)
                if count == self.confirmed and any(
                        track.speed_m_s is not None and track.speed_m_s > .001 for track in tracks):
                    raise ValueError("Replica still moving in the camera observations")
            except (RuntimeError, ValueError) as exc:
                reason = str(exc)
                continue
            self.confirmed = count
            self.poses = {pose.brick: pose for pose in poses}
            if self.directory:
                save_images(self.directory, frames)
            print(f"Visual check accepted {count} brick(s) at {trial.sim.data.time:.3f} s")
            return
        raise Fault(Issue.VISION, reason)


def alignment_pose(trial, index, guess, yaw):
    color = trial.initial[0].index(trial.names[index])
    return measured_pose(trial, color, guess, yaw, ("overhead", "oblique", "alignment"),
                         use_occlusion=True)[:3]


def close_alignment_pose(trial, index, guess, yaw):
    """Check the usual estimate against a closer view below the gripper."""
    color = trial.initial[0].index(trial.names[index])
    names = ("overhead", "oblique", "alignment", "alignment-close")
    frames = capture_simulation(trial.sim, names=names)
    origin = np.r_[DEST, HEIGHT]
    validate_pair(frames, now_s=trial.sim.data.time)
    seed = np.r_[guess-origin, yaw]
    baseline = close = None
    try:
        baseline = locate_color(frames[:3], color, seed)
    except ValueError:
        pass
    try:
        close = locate_color(frames[2:], color, seed)
    except ValueError:
        pass
    if close is None:
        if baseline is None:
            raise Fault(Issue.VISION, "Neither camera rig could locate the held brick")
        return baseline[:3] + origin
    if baseline is not None and np.linalg.norm(close[:3]-baseline[:3]) > .00125:
        raise Fault(Issue.VISION, "Close and wide alignment views disagree")
    return close[:3] + origin


def pickup_pose(trial, index, guess, yaw):
    names = ("supply-top", "supply-front", "supply-side")
    if trial.phase != "lift":
        return measured_pose(trial, index, guess, yaw, names)
    try:
        frames = capture_simulation(trial.sim, names=names)
        validate_pair(frames, now_s=trial.sim.data.time)
        centre = locate_color_centre(frames, index) + [*DEST, HEIGHT]
        print(f"Visual lift check saw the brick near {centre[2]*1000:.1f} mm")
        return np.r_[centre, yaw]
    except (RuntimeError, ValueError) as exc:
        raise Fault(Issue.VISION, str(exc)) from exc


def measured_pose(trial, index, guess, yaw, names, *, use_occlusion=False):
    frames = capture_simulation(trial.sim, names=names)
    try:
        validate_pair(frames, now_s=trial.sim.data.time)
        try:
            pose = locate_color(frames, index, np.r_[guess - [*DEST, HEIGHT], yaw])
        except ValueError:
            if not use_occlusion:
                raise
            pose = locate_color(frames, index, np.r_[guess - [*DEST, HEIGHT], yaw],
                                occlusions=robot_occlusions(trial.sim, names))
    except (RuntimeError, ValueError) as exc:
        raise Fault(Issue.VISION, str(exc)) from exc
    pose[:3] += [*DEST, HEIGHT]
    print(f"Visual pose estimated {np.round(pose[:3]*1000, 2)} mm")
    return pose


def run(target, *, images=None, visual_align=False, visual_pickup=False, close_align=False):
    plan = structural_plan(target, robot=True)
    monitor = VisualCheck(images, alternate=True)
    origin = np.r_[DEST, HEIGHT]
    cameras = camera_specs(origin)
    cameras.append(camera_spec("replica-alt", origin + [.13, .105, .14], origin))
    if visual_align:
        cameras.append(camera_spec("alignment", origin + [.11, .085, .09], origin))
    if close_align:
        if not visual_align:
            raise ValueError("Close alignment requires visual alignment")
        cameras.append(camera_spec("alignment-close", origin + [.075, -.095, .045],
                                   origin + [0, 0, .02]))
    if visual_pickup:
        station = np.array([.20, .075, .015])
        cameras.extend(camera_spec(name, station+offset, station) for name, offset in (
            ("supply-top", (0, 0, .205)), ("supply-front", (.08, .14, .13)),
            ("supply-side", (.145, -.04, .11))))
    trial = Assembly(plan.instructions(), target=target, visual_check=monitor, cameras=cameras,
                     visual_pose=(close_alignment_pose if close_align else alignment_pose)
                     if visual_align else None,
                     visual_pickup=pickup_pose if visual_pickup else None,
                     visual_support=monitor.support_position if visual_align else None)
    color_parts(trial)
    trial.sim.paused = False
    for _ in trial.run():
        pass
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, help="An unordered target exported by camera recovery")
    parser.add_argument("--images", type=Path, help="Save the latest accepted replica views")
    parser.add_argument("--visual-align", action="store_true", help="Use RGB for held-brick alignment")
    parser.add_argument("--visual-pickup", action="store_true", help="Use RGB for pickup and lift checks")
    parser.add_argument("--close-align", action="store_true", help="Experiment with a closer alignment view")
    args = parser.parse_args()
    try:
        if args.target:
            target = Target.loads(args.target.read_text(encoding="utf8"))
        else:
            source, _ = build_scene("single")
            target, _ = recover(capture(source))
        trial = run(target, images=args.images, visual_align=args.visual_align,
                    visual_pickup=args.visual_pickup, close_align=args.close_align)
    except (OSError, ValueError, Fault) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Replica verified at {trial.error_mm:.3f} mm and {trial.angle_deg:.3f} deg")


if __name__ == "__main__":
    main()
