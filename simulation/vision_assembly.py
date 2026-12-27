"""Plan from camera observations and visually check a simulated replica."""
import argparse
import json
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from itertools import combinations, product
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.ndimage import binary_opening
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from perception.camera import Frame, validate_pair
from perception.camera_recording import CameraCheckpoints
from perception.layout import (Estimate, PALETTE, POINTS, bounds, boxes, color_labels, locate_color,
                               locate_color_centre, locate_color_from_pairs, recover, refine_brick_shape)
from perception.tracking import PoseTracker
from perception.wrist_alignment import fit_body_edges, fit_faces, fit_pair, fit_settled_pose
from planning.structure import Brick, PLATE_HALF, Target, frame, yaw_matrix
from robotics.assembly import Assembly, DEST, HEIGHT, PICK, PITCH
from robotics.recovery import Fault, Issue
from robotics.verification import inspect
from robotics.visual_verification import verify_visual_placement
from simulation.brick import STUD_HEIGHT
from simulation.cameras import (WORKCELL_CAPTURE_RESOLUTION, WORKCELL_VIEWS, SimulationCameraStream,
                                camera_spec, camera_specs, capture, capture_simulation, overhead_backup_specs,
                                robot_occlusions)
from simulation.drop_demo import drop_demo
from simulation.gap_camera_concept import GAP_CAMERA, gap_camera_spec, wrist_face_camera_specs
from simulation.planning import structural_plan
from simulation.replica_viewer import ViewerClosed
from simulation.rehearsal import rehearsal
from simulation.target import plate_frame
from simulation.vision_demo import build_scene, save_images


def color_parts(trial):
    """Give the experimental RGB tracker distinguishable brick appearances."""
    model = trial.sim.model
    model.geom_matid[:] = -1
    model.geom_rgba[:, :3] = .24
    for index, name in enumerate(trial.stock_names):
        visible = (model.geom_bodyid == model.body(name).id) & (model.geom_group == 2)
        model.geom_rgba[visible, :3] = .08 + .70 * PALETTE[index]


def plate_views(frames, max_layer=4):
    """Keep only pixels inside the projection of the plate's usable build volume."""
    margin = .001  # Allow a slightly misplaced brick to remain visible.
    extent = PLATE_HALF*PITCH + margin
    top_z = (max_layer+1)*HEIGHT + STUD_HEIGHT + margin
    corners = np.array(list(product((-extent, extent), (-extent, extent), (-margin, top_z))))
    result = []
    for frame in frames:
        pixels = frame.camera.project(corners)
        size = [frame.camera.width, frame.camera.height]
        left, top = np.clip(np.floor(pixels.min(axis=0)).astype(int), 0, size)
        right, bottom = np.clip(np.ceil(pixels.max(axis=0)).astype(int)+1, 0, size)
        rows, cols = np.ogrid[top:bottom, left:right]
        inside = np.ones((bottom-top, right-left), dtype=bool)
        for a, b, offset in ConvexHull(pixels).equations:
            inside &= a*cols + b*rows + offset <= 0
        image = np.zeros_like(frame.rgb)
        region = np.s_[top:bottom, left:right]
        image[region] = np.where(inside[..., None], frame.rgb[region], 0)
        result.append(Frame(frame.camera, image, frame.captured_s))
    return tuple(result)


class WristInterface:
    def __init__(self, capture_views, monitor, directory, names, *, single_view=False):
        self.capture_views = capture_views
        self.monitor = monitor
        self.directory = directory
        self.names = names
        self.single_view = single_view
        self.samples = []

    def __call__(self, trial, index, support, guess):
        upper = Brick(*trial.instructions[index])
        origin = np.r_[DEST, HEIGHT]
        frames = self.capture_views(trial.sim, names=self.names)
        validate_pair(frames, now_s=trial.sim.data.time)
        if self.directory is not None:
            save_images(self.directory / f"wrist-{trial.sim.data.time:.3f}", frames)
        held_seed = np.r_[(guess-origin)*1000, upper.yaw, 0., 0.]
        held_color = trial.stock_slot(trial.names[index])
        if support is None:
            (held, held_rms), _ = fit_faces(frames, held_color, held_seed, single_view=self.single_view)
            if self.single_view:
                # The diagonal view sees the gap well, but its apparent width can
                # bias lateral range. Cross-check XY with the shared fixed cameras.
                try:
                    fixed = trial.visual_pose(trial, index, held[:3]*.001+origin, upper.yaw)
                except Fault as fault:
                    if fault.issue != Issue.VISION:
                        raise
                else:
                    fixed_xy = (fixed[:2]-origin[:2])*1000
                    if np.linalg.norm(fixed_xy-held[:2]) <= .65:
                        held[:2] = (fixed_xy+held[:2])*.5
            resting, support_rms = np.zeros(6), None
            offset = upper.world_pose(np.eye(4))[:3, 3]
            expected_yaw = upper.yaw
        else:
            lower = Brick(*trial.instructions[support])
            prior = self.monitor.support_pose(lower)
            support_seed = np.r_[(prior[:3, 3]-origin)*1000,
                                 np.rad2deg(np.arctan2(prior[1, 0], prior[0, 0])), 0., 0.]
            support_color = trial.stock_slot(trial.names[support])
            if len(frames) == 1 and not self.single_view:
                (held, held_rms), (resting, support_rms) = fit_pair(
                    frames[0], held_color, support_color, held_seed, support_seed)
            else:
                (held, held_rms), (resting, support_rms) = fit_faces(
                    frames, held_color, held_seed, support_color=support_color, support_seed=support_seed,
                    single_view=self.single_view)
            offset = yaw_matrix(-lower.yaw) @ np.array(
                [(upper.x-lower.x)*PITCH, (upper.y-lower.y)*PITCH, HEIGHT])
            expected_yaw = upper.yaw-lower.yaw
        axes = Rotation.from_euler("ZYX", resting[3:], degrees=True)
        goal = resting[:3]*.001 + axes.apply(offset)
        relative = axes.inv().apply(held[:3]-resting[:3])
        errors = relative-offset*1000
        yaw_error = (held[3]-resting[3]-expected_yaw+90) % 180-90
        self.samples.append(dict(time_s=trial.sim.data.time, brick=index+1,
                                 error_mm=errors.tolist(), cameras=self.names,
                                 yaw_error_deg=float(yaw_error), fit_rms_px=[held_rms, support_rms],
                                 held_pose=held.tolist(), support_pose=resting.tolist()))
        if self.directory is not None:
            # Record truth alongside RGB estimates for replay analysis only.
            sample = self.samples[-1]
            for key, brick_index in (("held_truth", index), ("support_truth", support)):
                if brick_index is None:
                    sample[key] = np.zeros(6).tolist()
                    continue
                body = trial.sim.data.body(trial.names[brick_index])
                rotation = Rotation.from_matrix(body.xmat.reshape(3, 3))
                sample[key] = np.r_[(body.xpos-origin)*1000,
                                    rotation.as_euler("ZYX", degrees=True)].tolist()
        print(f"Low wrist brick {index+1}: lateral {np.linalg.norm(errors[:2]):.3f} mm, "
              f"gap {errors[2]:.3f} mm, yaw error {yaw_error:.2f} deg", flush=True)
        return held[:3]*.001+origin, goal+origin


class VisualCheck:
    def __init__(self, directory=None, capture_views=capture_simulation, alternate=False,
                 extra_replica_views=(), survey_views=(), measure_tilt=False, guard_tilt=False,
                 settled_views=None):
        self.directory = directory
        self.capture_views = capture_views
        self.alternate = alternate
        self.extra_replica_views = extra_replica_views
        self.survey_views = survey_views
        self.settled_views = (settled_views if settled_views is not None else
                              ("overhead", "oblique", "replica-alt", "replica-low",
                               *extra_replica_views, *survey_views))
        self.confirmed = 0
        self.tracker = PoseTracker(track_colors=True)
        self.poses = {}
        self.settled_poses = {}
        self.measure_tilt = measure_tilt or guard_tilt
        self.guard_tilt = guard_tilt
        self.tilt_samples = []

    def support_pose(self, brick):
        if brick in self.settled_poses:
            pose = self.settled_poses[brick].copy()
            pose[:3, 3] += [*DEST, HEIGHT]
            return pose
        if brick not in self.poses:
            raise Fault(Issue.VISION, "No accepted observation for a supporting brick")
        observed = self.poses[brick]
        yaw = brick.yaw + (observed.yaw-brick.yaw+90) % 180-90
        return frame(observed.position + [*DEST, HEIGHT], yaw_matrix(yaw))

    def repair_pose(self, trial, index):
        """Observe a displaced brick without requiring it to pass placement tolerance."""
        brick = Brick(*trial.instructions[index])
        names = ("overhead", "oblique", "replica-alt", "replica-low", *self.survey_views)
        goal = brick.world_pose(np.eye(4))[:3, 3]
        previous = self.poses.get(brick)
        seed = np.r_[goal, brick.yaw] if previous is None else np.r_[previous.position, previous.yaw]
        try:
            views = available_views(self.capture_views, trial.sim, names)
            color = trial.stock_slot(trial.names[index])
            cropped = plate_views(views, max(row[2] for row in trial.instructions))
            try:
                pose, _ = fit_settled_pose([(view.camera, color_labels(view.rgb) == color)
                                            for view in cropped], np.r_[seed[:3]*1000, seed[3]])
                position = pose[:3]*.001
                axes = Rotation.from_euler("ZYX", pose[3:], degrees=True).as_matrix()
            except ValueError:
                localized = locate_color_from_pairs(cropped, color, seed)
                pose = refine_brick_shape(cropped, color, localized)
                position, axes = pose[:3], yaw_matrix(pose[3])
            if np.linalg.norm(position-goal) > .002:
                raise ValueError("Displaced brick is outside the screened re-grasp region")
        except ValueError as exc:
            raise Fault(Issue.VISION, str(exc)) from exc
        return frame(position+[*DEST, HEIGHT], axes)

    def __call__(self, trial, count):
        if trial.sim.data.time < self.tracker.last_s:
            self.tracker = PoseTracker(track_colors=True)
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
                needs_clearance = True
                try:
                    if attempt == 2 and self.survey_views:
                        names = ("overhead", "oblique", "replica-alt", "replica-low",
                                 *self.extra_replica_views, *self.survey_views)
                        frames = available_views(self.capture_views, trial.sim, names)
                        poses = self.fit_prefix(trial, count, plate_views(frames, max_layer))
                        observed = expected
                    else:
                        frames = self.capture_views(trial.sim)
                        validate_pair(frames, now_s=trial.sim.data.time)
                        observed, poses = recover(plate_views(frames, max_layer))
                except ValueError:
                    if not self.alternate:
                        raise
                    alternates = []
                    for name in ("overhead", "oblique"):
                        try:
                            pair = self.capture_views(trial.sim, names=(name, "replica-alt"))
                            validate_pair(pair, now_s=trial.sim.data.time)
                            layout, estimates = recover(plate_views(pair, max_layer))
                        except ValueError:
                            continue
                        alternates.append((layout, estimates, pair))
                    if not alternates or len({target for target, _, _ in alternates}) != 1:
                        if alternates:
                            raise ValueError("Replica camera pairs disagree")
                        frames = self.capture_views(
                            trial.sim, names=("overhead", "oblique", "replica-alt", "replica-low"))
                        validate_pair(frames, now_s=trial.sim.data.time)
                        try:
                            poses = self.fit_prefix(trial, count, plate_views(frames, max_layer))
                        except ValueError:
                            extra_names = self.extra_replica_views
                            if attempt:
                                extra_names += self.survey_views
                            if not extra_names:
                                raise
                            extra = self.capture_views(trial.sim, names=extra_names)
                            frames += extra
                            validate_pair(frames, now_s=trial.sim.data.time)
                            poses = self.fit_prefix(trial, count, plate_views(frames, max_layer))
                        observed = expected
                    else:
                        observed, poses, frames = alternates[0]
                if observed != expected:
                    raise ValueError("Observed layout disagrees with the placed prefix")
                corrected = []
                for pose in poses:
                    goal = pose.brick.world_pose(np.eye(4))[:3, 3]
                    error = np.linalg.norm(pose.position-goal)*1000
                    yaw = abs((pose.yaw-pose.brick.yaw+90) % 180-90)
                    if ((error > trial.tolerance.mm or yaw > trial.tolerance.degrees)
                            and error <= 2*trial.tolerance.mm and yaw <= 2*trial.tolerance.degrees):
                        refined = refine_brick_shape(frames, pose.color, np.r_[pose.position, pose.yaw])
                        error = np.linalg.norm(refined[:3]-goal)*1000
                        yaw = abs((refined[3]-pose.brick.yaw+90) % 180-90)
                        pose = replace(pose, position=refined[:3], yaw=refined[3],
                                       position_sigma_mm=None, yaw_sigma_deg=None)
                    if error > trial.tolerance.mm or yaw > trial.tolerance.degrees:
                        index = trial.instructions[:count].index(
                            (pose.brick.x, pose.brick.y, pose.brick.layer, pose.brick.yaw))
                        raise ValueError(f"Brick {index+1} observed pose exceeds tolerance "
                                         f"({error:.3f} mm, {yaw:.3f} deg)")
                    corrected.append(pose)
                poses = tuple(corrected)
                tracks = self.tracker.update(poses, frames[0].captured_s)
                if count == self.confirmed and any(
                        track.speed_m_s is not None and track.speed_m_s > .001 for track in tracks):
                    raise ValueError("Replica still moving in the camera observations")
            except (RuntimeError, ValueError) as exc:
                reason = str(exc)
                continue
            observed_poses = {pose.brick: pose for pose in poses}
            if self.measure_tilt:
                first = self.record_tilt(trial, observed_poses, count)
                if self.guard_tilt:
                    limit = trial.tolerance.degrees
                    suspects = tilt_flags(first, limit)
                    if suspects:
                        yield from trial.advance(.05)
                        second = self.record_tilt(trial, observed_poses, count)
                        persistent = suspects & tilt_flags(second, limit)
                        if persistent:
                            raise Fault(Issue.VISION, f"Fresh RGB confirms excessive settled tilt on "
                                                       f"brick {min(persistent)}")
            self.confirmed = count
            self.poses = observed_poses
            if self.directory:
                save_images(self.directory, frames)
            print(f"Visual check accepted {count} brick(s) at {trial.sim.data.time:.3f} s")
            return
        raise Fault(Issue.VISION, reason)

    def settled_snapshot(self, trial, expected):
        frames = available_views(self.capture_views, trial.sim, self.settled_views)
        validate_pair(frames, now_s=trial.sim.data.time)
        max_layer = max(brick.layer for brick in expected.values())
        labeled = self.label_prefix(expected, plate_views(frames, max_layer))
        poses = {}
        for color, brick in expected.items():
            seed = np.r_[brick.world_pose(np.eye(4))[:3, 3]*1000, brick.yaw]
            estimate, _ = fit_settled_pose([(camera, labels == color) for camera, labels in labeled], seed)
            axes = Rotation.from_euler("ZYX", estimate[3:], degrees=True).as_matrix()
            poses[brick] = frame(estimate[:3]*.001, axes)
        return max(view.captured_s for view in frames), poses

    def verify_settled(self, trial, count):
        """Require two independent, settled color and geometry observations."""
        expected = {trial.stock_slot(name): Brick(*row)
                    for name, row in zip(trial.names[:count], trial.instructions[:count], strict=True)}
        target = Target(tuple(expected.values()))
        for attempt in range(2):
            try:
                yield from trial.advance(.15)
                first = self.settled_snapshot(trial, expected)
                yield from trial.advance(.15)
                second = self.settled_snapshot(trial, expected)
                result = verify_visual_placement(target, first, second, trial.tolerance)
            except (ValueError, Fault) as exc:
                if isinstance(exc, Fault) and exc.issue != Issue.VISION:
                    raise
                fault = exc if isinstance(exc, Fault) else Fault(Issue.VISION, str(exc))
                if attempt or not (yield from trial.park_for_view()):
                    if fault is exc:
                        raise
                    raise fault from exc
                trial.recovery.record(trial, fault, "clear the view and capture two fresh placements")
            else:
                self.settled_poses = second[1]
                print(f"Two RGB captures verified placement of {count} brick(s)", flush=True)
                return result

    def record_tilt(self, trial, poses, count):
        """Compare fresh RGB tilt estimates with simulation truth for replay diagnostics."""
        names = ("overhead", "oblique", "replica-alt", "replica-low")
        names += self.extra_replica_views + self.survey_views
        now = trial.sim.data.time
        record = dict(time_s=now, phase=trial.phase, bricks=[])
        self.tilt_samples.append(record)
        try:
            frames = self.capture_views(trial.sim, names=names)
            validate_pair(frames, now_s=now)
            max_layer = max(brick.layer for brick in poses)
            views = [(view.camera, color_labels(view.rgb)) for view in plate_views(frames, max_layer)]
        except (RuntimeError, ValueError) as exc:
            record["error"] = str(exc)
            print(f"Replica tilt survey unavailable: {exc}", flush=True)
            return record

        plate_axes = plate_frame(trial.sim.data)[:3, :3]
        for index, row in enumerate(trial.instructions[:count]):
            brick = Brick(*row)
            estimate = poses[brick]
            seed = np.r_[estimate.position*1000, estimate.yaw]
            sample = dict(brick=index+1, grid=list(row))
            record["bricks"].append(sample)
            try:
                pose, rms = fit_settled_pose(
                    [(camera, labels == estimate.color) for camera, labels in views], seed)
            except ValueError as exc:
                sample["error"] = str(exc)
                message = f"withheld ({exc})"
            else:
                pitch, roll = map(float, pose[4:])
                normal_z = Rotation.from_euler("ZYX", pose[3:], degrees=True).as_matrix()[2, 2]
                tilt = float(np.rad2deg(np.arccos(np.clip(normal_z, -1., 1.))))
                sample.update(rgb_tilt_deg=tilt, rgb_pitch_deg=pitch, rgb_roll_deg=roll,
                              rms_px=rms)
                message = f"{tilt:.3f} deg"
                try:
                    from perception.calibration import fit_brick_corners

                    position, axes, error, covariance = fit_brick_corners(
                        [(camera, labels == estimate.color) for camera, labels in views],
                        np.r_[pose[:3]*.001, pose[3:]])
                except (ImportError, ValueError) as exc:
                    sample["corner_fit_withheld"] = str(exc)
                else:
                    sample["corner_fit"] = dict(
                        position_mm=(position*1000).tolist(), rms_px=float(error),
                        tilt_deg=float(np.rad2deg(np.arccos(np.clip(axes[2, 2], -1., 1.)))),
                        position_sigma_mm=float(1000*np.sqrt(np.trace(covariance[:3, :3]))))
            # Read simulator orientation only after fitting, to score the RGB observation.
            body = trial.sim.data.body(trial.names[index])
            normal = body.xmat.reshape(3, 3)[:, 2]
            truth = float(np.rad2deg(np.arccos(np.clip(plate_axes[:, 2] @ normal, -1., 1.))))
            sample["sim_tilt_deg"] = truth
            print(f"Replica tilt brick {index+1}: RGB {message}, simulator {truth:.3f} deg",
                  flush=True)
        return record

    @staticmethod
    def label_prefix(expected, frames):
        visible = set()
        labeled = []
        for view in frames:
            labels = color_labels(view.rgb)
            labeled.append((view.camera, labels))
            visible.update(detected := boxes(view.rgb))
            if unexpected := detected.keys()-expected.keys():
                # An antialiased seam can mix two brick colors into a third palette color.
                for color in unexpected:
                    if binary_opening(labels == color, structure=np.ones((3, 3))).sum() >= 40:
                        raise ValueError("Replica contains an unexpected brick color")
        if not expected.keys() <= visible:
            raise ValueError("Replica colors disagree with the placed prefix")
        return labeled

    @staticmethod
    def fit_prefix(trial, count, frames):
        """Check each planned brick in its own visible views after occlusion."""
        expected = {trial.stock_slot(name): Brick(*row)
                    for name, row in zip(trial.names[:count], trial.instructions[:count], strict=True)}
        labeled = VisualCheck.label_prefix(expected, frames)
        estimates = []
        for color, brick in expected.items():
            seed = np.r_[brick.world_pose(np.eye(4))[:3, 3], brick.yaw]
            # Different camera pairs can retain different edges of a partly occluded brick.
            candidates = []
            for pair in combinations(frames, 2):
                try:
                    pose = locate_color(pair, color, seed)
                except ValueError:
                    continue
                pose[3] = seed[3] + (pose[3]-seed[3]+90) % 180-90
                candidates.append(pose)
            if len(candidates) < 2:
                try:
                    observed = fit_body_edges(
                        [(camera, labels == color) for camera, labels in labeled],
                        seed*np.array([1000., 1000., 1000., 1.]),
                        tolerance_mm=trial.tolerance.mm, tolerance_deg=trial.tolerance.degrees)
                except ValueError as exc:
                    raise ValueError(f"Too few consistent replica views for brick {color+1}. {exc}") from exc
                observed[:3] *= .001
            else:
                poses = np.stack(candidates)
                observed = np.median(poses, axis=0)
                agrees = ((np.linalg.norm(poses[:, :3]-observed[:3], axis=1) <= trial.tolerance.mm*.001)
                          & (abs(poses[:, 3]-observed[3]) <= trial.tolerance.degrees))
                if agrees.sum() < max(2, len(poses)//2+1):
                    raise ValueError(f"Replica camera pairs disagree on brick {color+1}")
            estimates.append(Estimate(color, brick, observed[:3], observed[3], None))
        return tuple(estimates)


def tilt_flags(record, limit):
    """A narrow evidence gate for pose fits that agree beyond the near-limit band."""
    suspects = set()
    for sample in record["bricks"]:
        if "corner_fit" not in sample:
            continue
        edge = sample["rgb_tilt_deg"]
        corner = sample["corner_fit"]["tilt_deg"]
        if min(edge, corner) > limit+.25 and abs(edge-corner) <= .45:
            suspects.add(sample["brick"])
    return suspects


ALIGNMENT_VIEWS = ("overhead", "oblique", "alignment")
HELD_CAMERA_RIGS = {
    "standard": ALIGNMENT_VIEWS,
    "two": ALIGNMENT_VIEWS[:2],
    "low-third": (*ALIGNMENT_VIEWS[:2], "alignment-low"),
    "wrist": (*ALIGNMENT_VIEWS[:2], "alignment-low", "alignment-wrist"),
}


class HeldTrack:
    """Keep a coarse, fresh RGB position while the loaded arm approaches."""

    def __init__(self):
        self.sample = None
        self.observations = 0

    def update(self, trial, frames):
        index = trial.completed
        if index >= len(trial.names) or trial.phase not in ("align", "correct", "seat"):
            return
        color = trial.stock_slot(trial.names[index])
        x, y, _, _ = trial.instructions[index]
        wrist = trial.kin.forward(trial.robot.positions[:5], np.eye(4))
        origin = np.r_[DEST, HEIGHT]
        seed = np.r_[np.array([x, y])*PITCH, wrist[2, 3]-PICK-HEIGHT/2]
        try:
            centre = locate_color_centre(frames, color, near=seed)
        except ValueError:
            return
        position = centre + origin - [0, 0, HEIGHT/2]
        self.sample = (index, frames[0].captured_s, position)
        self.observations += 1

    def guess(self, index, now, prior):
        if self.sample is None:
            return None
        brick, captured, position = self.sample
        if (brick == index and 0 <= now-captured <= .15
                and np.linalg.norm(position-prior) <= .004):
            return position
        return None


def alignment_pose(trial, index, guess, yaw, *, capture_views=capture_simulation, track=None,
                   refine_shape=False, names=ALIGNMENT_VIEWS):
    color = trial.stock_slot(trial.names[index])
    try:
        return measured_pose(trial, color, guess, yaw, names,
                             use_occlusion=True, capture_views=capture_views, refine_shape=refine_shape)[:3]
    except Fault as fault:
        tracked = track.guess(index, trial.sim.data.time, guess) if track is not None else None
        if tracked is None or fault.issue != Issue.VISION:
            raise
        return measured_pose(trial, color, tracked, yaw, names,
                             use_occlusion=True, capture_views=capture_views, refine_shape=refine_shape)[:3]


def close_alignment_pose(trial, index, guess, yaw, *, capture_views=capture_simulation):
    """Check the usual estimate against a closer view below the gripper."""
    color = trial.stock_slot(trial.names[index])
    names = ("overhead", "oblique", "alignment", "alignment-close")
    frames = capture_views(trial.sim, names=names)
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


def tray_pickup_pose(frames, color, seed):
    """Confirm upright stock and clearance in the calibrated pickup fixture."""
    masks = [(view.camera, color_labels(view.rgb)) for view in frames]
    try:
        pose = locate_color(frames, color, seed)
    except ValueError:
        pose = locate_color_from_pairs(frames, color, seed)
    if np.linalg.norm(pose[:2]-seed[:2]) > .003 or abs(pose[2]+HEIGHT) > .0006:
        raise ValueError("Stock is outside its pickup slot or above the tray")
    fitted, _ = fit_settled_pose([(camera, labels == color) for camera, labels in masks],
                                np.r_[pose[:3]*1000, pose[3]])
    if abs(fitted[2]+HEIGHT*1000) > .6 or np.linalg.norm(fitted[4:]) > 2.5:
        raise ValueError("RGB does not show upright stock resting on the tray")

    # Project the jaw envelope into the fixed views. The arm can obscure the
    # overhead view while both oblique cameras still see the tray.
    clearance = pose[:3] + np.array(list(product((-.024, .024), (-.020, .020), (0., .025))))
    visible = 0
    nearby = set()
    for camera, labels in masks:
        left, top, right, bottom = bounds(camera, clearance)
        if min(left, top) < 0 or right >= camera.width or bottom >= camera.height:
            continue
        region = labels[int(top):int(np.ceil(bottom))+1, int(left):int(np.ceil(right))+1]
        if np.count_nonzero(region == color) >= 40:
            visible += 1
        for other in set(np.unique(region)) - {-1, color}:
            if binary_opening(region == other, structure=np.ones((3, 3))).sum() >= 40:
                nearby.add(other)
    if visible < 2:
        raise ValueError("Too few cameras can see the pickup clearance")
    for other in nearby:
        try:
            centre = locate_color_centre(frames, other)
        except ValueError as exc:
            raise ValueError("Pickup cameras cannot locate a possible obstruction") from exc
        # Image projections overlap even for adjacent clear stock slots.
        # Check the reconstructed centre before deciding the jaw is blocked.
        if np.all(np.abs(centre[:2]-pose[:2]) < [.041, .035]):
            raise ValueError("Another visible brick blocks the pickup clearance")
    return pose


def pickup_pose(trial, index, guess, yaw, *, capture_views=capture_simulation,
                names=("supply-top", "supply-front", "supply-side"), shared_views=False):
    origin = np.r_[DEST, HEIGHT]

    if shared_views and trial.phase != "lift":
        try:
            frames = capture_views(trial.sim, names=names)
            validate_pair(frames, now_s=trial.sim.data.time)
            pose = tray_pickup_pose(frames, index, np.r_[guess-origin, yaw])
        except (RuntimeError, ValueError) as exc:
            raise Fault(Issue.VISION, f"Pickup tray check failed. {exc}") from exc
        return pose + np.r_[origin, 0.]

    def stock_views(sim, *, names):
        points = POINTS @ yaw_matrix(yaw).T + guess-origin
        padding = np.array(list(product((-.004, .004), repeat=3)))
        envelope = (points[:, None] + padding).reshape(-1, 3)
        result = []
        for view in capture_views(sim, names=names):
            box = bounds(view.camera, envelope)
            size = [view.camera.width, view.camera.height]
            left, top = np.clip(np.floor(box[:2]).astype(int), 0, size)
            right, bottom = np.clip(np.ceil(box[2:]).astype(int)+1, 0, size)
            rgb = np.zeros_like(view.rgb)
            rgb[top:bottom, left:right] = view.rgb[top:bottom, left:right]
            result.append(Frame(view.camera, rgb, view.captured_s))
        return tuple(result)

    if trial.phase != "lift":
        try:
            return measured_pose(trial, index, guess, yaw, names, capture_views=capture_views)
        except Fault as fault:
            if fault.issue != Issue.VISION:
                raise
            return measured_pose(trial, index, guess, yaw, names, capture_views=stock_views)
    try:
        frames = capture_views(trial.sim, names=names)
        validate_pair(frames, now_s=trial.sim.data.time)
        try:
            centre = locate_color_centre(frames, index) + origin
        except ValueError:
            try:
                cropped = stock_views(trial.sim, names=names)
                validate_pair(cropped, now_s=trial.sim.data.time)
                centre = locate_color_centre(cropped, index) + origin
            except ValueError:
                # The gripper can hide most of the overhead silhouette and bias its box midpoint.
                # With two agreeing outlines, fit the known brick near the commanded lift pose.
                seed = np.r_[guess-origin, yaw]
                candidates = []
                for pair in combinations(frames, 2):
                    try:
                        pose = locate_color(pair, index, seed)
                    except ValueError:
                        continue
                    candidates.append(pose[:3])
                if not candidates or any(np.linalg.norm(a-b) > .003
                                         for a, b in combinations(candidates, 2)):
                    raise ValueError("Camera views could not confirm the lifted brick")
                centre = np.median(candidates, axis=0) + origin
        print(f"Visual lift check saw the brick near {centre[2]*1000:.1f} mm")
        return np.r_[centre, yaw]
    except (RuntimeError, ValueError) as exc:
        raise Fault(Issue.VISION, str(exc)) from exc


def available_views(capture_views, sim, names):
    """Keep fresh views when a camera drops out of a synchronous recovery capture."""
    now = sim.data.time
    try:
        captured = capture_views(sim, names=names)
    except (ValueError, RuntimeError):
        captured = []
        for name in names:
            try:
                captured.extend(capture_views(sim, names=(name,)))
            except (ValueError, RuntimeError):
                continue
    present = {}
    for view in captured:
        try:
            validate_pair((view,), now_s=now)
        except ValueError:
            continue
        present[view.camera.name] = view
    frames = tuple(present.values())
    validate_pair(frames, now_s=now)
    return frames


def recovery_pose(trial, index, prior, *, capture_views=capture_simulation):
    """Locate detached, upright table stock from agreeing RGB views."""
    names = ("overhead", "oblique", "replica-alt", "supply-top", "supply-front", "supply-side")
    origin = np.r_[DEST, HEIGHT]
    try:
        frames = available_views(capture_views, trial.sim, names)
        observations = []
        for pair in combinations(frames, 2):
            try:
                if prior is None:
                    centre = locate_color_centre(pair, index)
                    seeds = [np.r_[centre[:2], -HEIGHT, yaw] for yaw in range(0, 180, 30)]
                else:
                    seeds = [np.r_[prior[:3]-origin, prior[3]]]
                for seed in seeds:
                    try:
                        pose = locate_color(pair, index, seed)
                    except ValueError:
                        continue
                    if abs(pose[2]+HEIGHT) <= .0005:
                        observations.append((pose, {f.camera.name for f in pair}))
            except ValueError:
                continue
        if not observations:
            raise ValueError("Detached brick was not seen upright on the table")
        def agrees(first, second):
            return (np.linalg.norm(first[:3]-second[:3]) <= .001
                    and abs((first[3]-second[3]+90) % 180-90) <= 3)

        candidates = []
        required = 3 if prior is None else 2
        for reference, _ in observations:
            if prior is not None and not agrees(reference, prior-np.r_[origin, 0.]):
                continue
            cluster = [(pose, views) for pose, views in observations if agrees(pose, reference)]
            count = len(set().union(*(views for _, views in cluster)))
            if count >= required:
                candidates.append((count, reference, cluster))
        if not candidates:
            raise ValueError(f"Recovery pose needs corroboration from {required} cameras")
        count, reference, cluster = max(candidates, key=lambda candidate: candidate[0])
        if any(other_count == count and not agrees(reference, pose)
               for other_count, pose, _ in candidates):
            raise ValueError("Recovery views disagree on the detached brick pose")
        poses = np.stack([pose for pose, _ in cluster])
        poses[:, 3] = reference[3]+(poses[:, 3]-reference[3]+90) % 180-90
        return np.median(poses, axis=0) + np.r_[origin, 0.]
    except (RuntimeError, ValueError) as exc:
        raise Fault(Issue.VISION, str(exc)) from exc


def measured_pose(trial, index, guess, yaw, names, *, use_occlusion=False,
                  capture_views=capture_simulation, refine_shape=False):
    try:
        frames = capture_views(trial.sim, names=names)
        validate_pair(frames, now_s=trial.sim.data.time)
        seed = np.r_[guess - [*DEST, HEIGHT], yaw]
        try:
            pose = locate_color(frames, index, seed)
        except ValueError:
            if not use_occlusion:
                raise
            camera = frames[0].camera
            occlusions = robot_occlusions(trial.sim, tuple(view.camera.name for view in frames),
                                          resolution=(camera.width, camera.height))
            try:
                pose = locate_color(frames, index, seed, occlusions=occlusions)
            except ValueError:
                if len(frames) < 3:
                    raise
                pose = locate_color_from_pairs(frames, index, seed, occlusions=occlusions)
                print("Held RGB pose recovered from a camera pair", flush=True)
        if refine_shape:
            pose = refine_brick_shape(frames, index, pose, tilt_prior=(-.9, -.2))
    except (RuntimeError, ValueError) as exc:
        raise Fault(Issue.VISION, str(exc)) from exc
    pose[:3] += [*DEST, HEIGHT]
    print(f"Visual pose estimated {np.round(pose[:3]*1000, 2)} mm")
    return pose


def run(target, *, images=None, visual_align=False, visual_pickup=False, close_align=False,
        grip_attempts=1, pose_fit=None, held_camera_rig=None, final_align=None, viewer=False,
        wrist_align=False, wrist_pair=None, measure_tilt=False, guard_tilt=False,
        inject_drop=False, rework_top=False, guard_seating=False, plan=None, viewer_factory=None,
        spare_stock=False, checkpoint_path=None, vision_only_seating=False, camera_checkpoints=None):
    if camera_checkpoints is not None and (not vision_only_seating or viewer or viewer_factory is not None
                                           or grip_attempts != 1 or pose_fit == "auto"):
        raise ValueError("Camera checkpoint traces require one headless vision-only seating run")
    if vision_only_seating:
        if rework_top or guard_seating or inject_drop or spare_stock:
            raise ValueError("Vision-only seating uses its own recovery and press routine")
        if close_align or wrist_pair or held_camera_rig is not None or final_align is False:
            raise ValueError("Vision-only seating uses the three shared cameras and one wrist camera")
        visual_align = visual_pickup = True
        final_align, wrist_align, wrist_pair = True, True, False
    if held_camera_rig is None:
        held_camera_rig = "standard" if close_align or not visual_align else "low-third"
    if final_align is None:
        final_align = visual_align and (held_camera_rig == "low-third" or wrist_align or wrist_pair is True)
    if wrist_pair is None:
        wrist_pair = visual_align and final_align and not close_align
    wrist_align = wrist_align or wrist_pair
    if wrist_align and not (visual_align and final_align):
        raise ValueError("Wrist cameras require RGB final descent alignment")
    if pose_fit is None:
        pose_fit = "contour" if final_align else "bounds"
    if held_camera_rig not in HELD_CAMERA_RIGS:
        raise ValueError("Unknown held-brick camera rig")
    if held_camera_rig != "standard" and (not visual_align or close_align):
        raise ValueError("Custom held-brick cameras require --visual-align without --close-align")
    if plan is None:
        plan = structural_plan(target, robot=True, prefer_open_slots=visual_align)
    if grip_attempts < 1:
        raise ValueError("At least one grip attempt is required")
    if pose_fit not in ("bounds", "contour", "auto"):
        raise ValueError("Unknown held-brick pose fit")
    if pose_fit != "bounds" and (not visual_align or close_align):
        raise ValueError("Contour fitting requires standard RGB alignment")

    run_replica = partial(build_replica, viewer=viewer, wrist_align=wrist_align,
                          wrist_pair=wrist_pair, measure_tilt=measure_tilt, guard_tilt=guard_tilt,
                          inject_drop=inject_drop, rework_top=rework_top, force_guided=guard_seating,
                          viewer_factory=viewer_factory, spare_stock=spare_stock,
                          checkpoint_path=checkpoint_path, vision_only_seating=vision_only_seating,
                          camera_checkpoints=camera_checkpoints)

    def build(rows):
        if pose_fit != "auto":
            return run_replica(target, rows, images, visual_align, visual_pickup, close_align,
                               pose_fit == "contour", held_camera_rig, final_align)
        try:
            return run_replica(target, rows, images, visual_align, visual_pickup, close_align,
                               False, held_camera_rig, final_align, hold_failure=False)
        except Fault as exc:
            print(f"Bounds fit trial stopped: {exc}. Trying contour fitting in a fresh workcell.")
            return run_replica(target, rows, images, visual_align, visual_pickup, close_align,
                               True, held_camera_rig, final_align)

    if grip_attempts == 1:
        return build(plan.instructions())

    def execute(rows):
        nonlocal trial
        trial = build(rows)
        return trial

    trial = None
    rehearsal(target, plan.order, plan.instructions(), execute=execute, max_attempts=grip_attempts)
    return trial


def build_replica(target, rows, images, visual_align, visual_pickup, close_align, refine_shape,
                  held_camera_rig="standard", final_align=False, *, brick_decoration=None,
                  held_estimator=None, held_resolution=None, compliant=False, trace_seating=False,
                  force_guided=False, viewer=False, hold_failure=True, wrist_align=False,
                  wrist_pair=False, measure_tilt=False, guard_tilt=False, inject_drop=False,
                  rework_top=False, viewer_factory=None, verify_rgb=True, spare_stock=False,
                  checkpoint_path=None, vision_only_seating=False, camera_checkpoints=None):
    wrist_align = wrist_align or wrist_pair
    embedded = viewer_factory is not None
    viewer = viewer or embedded
    origin = np.r_[DEST, HEIGHT]
    inspection_cameras = (overhead_backup_specs(origin)
                          if not vision_only_seating and (viewer or visual_align) else [])
    inspection_names = tuple(spec["name"] for spec in inspection_cameras)

    def read_cameras(sim, names):
        if any(name in inspection_names for name in names):
            return capture_simulation(sim, names=names)
        # Handoff a frame from the exact controller checkpoint so simulated
        # occlusion masks and RGB describe the same instant.
        source = detail_stream if held_resolution is not None and names == held_views else stream
        if (embedded or vision_only_seating) and source is stream:
            return stream.checkpoint(sim.data.time, names)
        source.tick(sim.data.time, force=True)
        return source.read(sim.data.time, names)

    def capture_views(sim, *, names=("overhead", "oblique")):
        if camera_checkpoints is not None:
            return camera_checkpoints.capture(sim.data.time, names, lambda: read_cameras(sim, names))
        return read_cameras(sim, names)

    def capture_settled(sim, *, names):
        if camera_checkpoints is not None:
            return camera_checkpoints.capture(sim.data.time, names,
                                              lambda: settled_stream.checkpoint(sim.data.time, names))
        return settled_stream.checkpoint(sim.data.time, names)

    extra_views = (("alignment-low",) if not vision_only_seating and visual_align
                   and held_camera_rig in ("low-third", "wrist") else ())
    monitor = VisualCheck(images, capture_views=capture_settled if vision_only_seating else capture_views,
                          alternate=True,
                          extra_replica_views=extra_views, survey_views=inspection_names if visual_align else (),
                          measure_tilt=measure_tilt, guard_tilt=guard_tilt,
                          settled_views=WORKCELL_VIEWS if vision_only_seating else None)
    face_cameras = ((gap_camera_spec(),) if vision_only_seating else
                    wrist_face_camera_specs() if viewer or wrist_pair else ())
    wrist_names = tuple(spec["name"] for spec in face_cameras) if wrist_pair or vision_only_seating else (GAP_CAMERA,)
    interface = (WristInterface(capture_views, monitor, images, wrist_names, single_view=vision_only_seating)
                 if wrist_align else None)
    cameras = camera_specs(origin, shared_workcell=vision_only_seating)
    if vision_only_seating:
        cameras.extend(face_cameras)
    else:
        cameras.append(camera_spec("replica-alt", origin + [.13, .105, .14], origin))
        cameras.append(camera_spec("replica-low", origin + [-.15, -.05, .040], origin + [0, 0, .016]))
        cameras.extend(face_cameras)
        if wrist_align and (viewer or not wrist_pair):
            cameras.append(gap_camera_spec())
        if visual_align:
            if held_camera_rig == "standard":
                cameras.append(camera_spec("alignment", origin + [.11, .085, .09], origin))
            elif held_camera_rig in ("low-third", "wrist"):
                cameras.append(camera_spec("alignment-low", origin + [-.15, .10, .065],
                                           origin + [0, 0, .018]))
            if held_camera_rig == "wrist":
                cameras.append(dict(camera_spec("alignment-wrist", [-.070, -.055, -.077],
                                                [-.005, 0., -.108]), mount="gripper"))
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
    track = HeldTrack() if visual_align and not close_align and not vision_only_seating else None
    held_views = WORKCELL_VIEWS if vision_only_seating else HELD_CAMERA_RIGS[held_camera_rig]
    align = close_alignment_pose if close_align else partial(
        alignment_pose, track=track, refine_shape=refine_shape, names=held_views)
    align = partial(align, capture_views=capture_views)
    if held_estimator is not None:
        align = partial(held_estimator, contour=align, capture_views=capture_views, names=held_views)
    pickup = partial(pickup_pose, capture_views=capture_views)
    if vision_only_seating:
        pickup = partial(pickup, names=WORKCELL_VIEWS, shared_views=True)
    trial = Assembly(rows, target=target, visual_check=monitor if verify_rgb and not vision_only_seating else None,
                     cameras=[*cameras, *inspection_cameras],
                     visual_pose=align if visual_align else None,
                     visual_pickup=pickup if visual_pickup else None,
                     visual_support=monitor.support_pose if visual_align else None,
                     visual_recovery=(partial(recovery_pose, capture_views=capture_views)
                                      if visual_pickup and not vision_only_seating else None),
                     visual_final_align=final_align, brick_decoration=brick_decoration,
                     compliant=compliant, trace_seating=trace_seating or wrist_align,
                     force_guided=force_guided, visual_interface=interface,
                     visual_plate_interface=wrist_pair or vision_only_seating, guide_contact=wrist_pair,
                     rework_top=rework_top,
                     adaptive_recovery=embedded or visual_pickup and visual_align,
                     spare_stock=spare_stock,
                     visual_repair=monitor.repair_pose if visual_align and not vision_only_seating else None,
                     checkpoint_path=checkpoint_path,
                     visual_seating=monitor.verify_settled if vision_only_seating else None)
    colors = trial.sim.model.geom_rgba.copy() if brick_decoration is not None else None
    color_parts(trial)
    if colors is not None:
        model = trial.sim.model
        decoration = [i for i in range(model.ngeom) if "_tag_" in model.geom(i).name]
        model.geom_rgba[decoration] = colors[decoration]
    trial.sim.paused = False
    with ExitStack() as stack:
        preview = None
        camera_names = [camera["name"] for camera in cameras]
        if viewer:
            from simulation.replica_viewer import ReplicaViewer

            primary = held_views if visual_align else ("overhead", "oblique", "replica-low")
            if wrist_pair or (viewer_factory is not None and not visual_align):
                primary = (*(spec["name"] for spec in face_cameras), "overhead")
            if vision_only_seating:
                primary = (GAP_CAMERA, "overhead", "oblique")
            preview_names = [*camera_names, *inspection_names]
            create_viewer = viewer_factory or ReplicaViewer
            preview = stack.enter_context(create_viewer(trial, preview_names, primary))
            if hold_failure:
                trial.recovery_prompt = getattr(preview, "recovery_pause", None)
        continuous_views = (held_views if track is not None else ("overhead",)) if embedded else camera_names
        # The embedded workcell already renders its visible panels. Render
        # perception views on demand for the four-camera rig.
        continuous = (viewer and not embedded) if vision_only_seating else (not embedded or track is not None)
        stream_options = {"resolution": WORKCELL_CAPTURE_RESOLUTION} if vision_only_seating else {}
        stream = None
        if camera_checkpoints is None or not camera_checkpoints.replay:
            stream = stack.enter_context(SimulationCameraStream(trial.sim, names=continuous_views, **stream_options))
            if vision_only_seating:
                settled_stream = stack.enter_context(SimulationCameraStream(
                    trial.sim, names=WORKCELL_VIEWS, resolution=(1280, 960)))
        if held_resolution is not None:
            detail_stream = stack.enter_context(SimulationCameraStream(
                trial.sim, names=held_views, resolution=held_resolution))
        if continuous:
            stream.tick(trial.sim.data.time)
        if preview is not None and not embedded:
            preview.publish(stream.read(trial.sim.data.time))
        steps = drop_demo(trial) if inject_drop else trial.run()
        deadline = monotonic()
        steps_per_frame = 64 if embedded else 32
        try:
            while True:
                if preview is not None and not preview.is_running():
                    raise ViewerClosed()
                for _ in range(steps_per_frame if preview is not None else 1):
                    next(steps)
                    if continuous:
                        previous = stream.capture_sets
                        stream.tick(trial.sim.data.time)
                        if stream.capture_sets != previous:
                            if preview is not None and not embedded:
                                preview.publish(stream.read(trial.sim.data.time))
                            if track is not None:
                                track.update(trial, stream.read(trial.sim.data.time, held_views))
                if preview is not None:
                    preview.show()
                    deadline = max(deadline + .016, monotonic())
                    sleep(max(0., deadline-monotonic()))
        except StopIteration:
            if camera_checkpoints is not None:
                camera_checkpoints.finish()
            if preview is not None:
                if viewer_factory is None:
                    hold_replica(preview, "Build verified")
                else:
                    preview.show("Build verified")
        except Fault as fault:
            fault.replica = dict(
                phase=trial.phase, simulated_s=trial.sim.data.time, placed=trial.completed,
                connected=None if vision_only_seating else sum(
                    trial.links.connected(trial.plate, trial.sim.model.body(name).id) for name in trial.names),
                peak_press_n=trial.peak_press,
                mm=trial.result.mm if trial.result else None,
                degrees=trial.result.degrees if trial.result else None,
                retries=sum(trial.recovery.attempts.values()))
            if (rework_top and fault.issue == Issue.DISTURBED and trial.phase == "stability"
                    and images is not None and checkpoint_path != images / "recovery-checkpoint.json"):
                prefix = trial.completed
                while prefix and inspect(trial, prefix).reason:
                    prefix -= 1
                images.mkdir(parents=True, exist_ok=True)
                (images / "recovery-checkpoint.json").write_text(json.dumps(
                    dict(fault=str(fault), time_s=trial.sim.data.time,
                         verified_prefix=trial.instructions[:prefix],
                         remaining=trial.instructions[prefix:],
                         connected=fault.replica["connected"]), indent=2), encoding="utf8")
            if monitor.measure_tilt and trial.phase == "stability" and monitor.confirmed == len(rows):
                monitor.record_tilt(trial, monitor.poses, monitor.confirmed)
            if preview is not None and hold_failure:
                if viewer_factory is None:
                    hold_replica(preview, str(fault))
                else:
                    preview.show(str(fault))
            raise
        finally:
            steps.close()
            if monitor.measure_tilt and images is not None:
                images.mkdir(parents=True, exist_ok=True)
                fit = "contour" if refine_shape else "bounds"
                (images / f"replica-tilt-{fit}.json").write_text(
                    json.dumps(monitor.tilt_samples, indent=2), encoding="utf8")
            if wrist_align and images is not None:
                images.mkdir(parents=True, exist_ok=True)
                fit = "contour" if refine_shape else "bounds"
                (images / f"wrist-{fit}.json").write_text(json.dumps(
                    dict(observations=interface.samples, contacts=trial.seating_trace,
                         connected=sum(trial.links.connected(trial.plate, trial.sim.model.body(name).id)
                                       for name in trial.names),
                         verified=trial.completed, final_verified=trial.phase == "verified",
                         peak_force_n=trial.peak_press), indent=2), encoding="utf8")
    trial.camera_metrics = dict(capture_sets=stream.capture_sets if stream is not None else 0,
                                render_time_s=round(stream.render_time_s, 3) if stream is not None else 0.,
                                held_observations=track.observations if track is not None else 0)
    return trial


def hold_replica(viewer, outcome):
    print(f"{outcome}. Close the MuJoCo window to exit.", flush=True)
    viewer.show(f"{outcome}\nClose the window to exit")
    while viewer.is_running():
        sleep(.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, help="An unordered target exported by camera recovery")
    parser.add_argument("--images", type=Path, help="Save the latest accepted replica views")
    parser.add_argument("--measure-tilt", action="store_true",
                        help="Log settled RGB tilt estimates alongside simulator reference values")
    parser.add_argument("--guard-tilt", action="store_true",
                        help="Stop when two fresh settled captures corroborate excessive tilt")
    parser.add_argument("--drop-demo", action="store_true",
                        help="Open the jaw once during lift to exercise RGB recovery in simulation")
    parser.add_argument("--rework-top", action="store_true",
                        help="Screen removal of an isolated final pose failure before re-picking it")
    parser.add_argument("--guard-seating", action="store_true",
                        help="Start ordinary RGB placements with the slower guided press")
    parser.add_argument("--vision-only-seating", action="store_true",
                        help="Rehearse bounded seating and RGB verification without simulated force-based decisions")
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--record-cameras", type=Path, help="Save the vision-only seating camera checkpoints")
    trace.add_argument("--replay-cameras", type=Path, help="Use saved RGB at the same simulated checkpoints")
    parser.add_argument("--spare-stock", action="store_true",
                        help="Load a spare brick when the build has an empty stock slot")
    parser.add_argument("--viewer", action="store_true", help="Watch the camera-guided build in MuJoCo")
    parser.add_argument("--visual-align", action="store_true", help="Use RGB for held-brick alignment")
    parser.add_argument("--visual-pickup", action="store_true", help="Use RGB for pickup and lift checks")
    parser.add_argument("--close-align", action="store_true", help="Experiment with a closer alignment view")
    parser.add_argument("--held-camera-rig", choices=HELD_CAMERA_RIGS,
                        help="Select the views used for held-brick alignment")
    parser.add_argument("--final-align", action=argparse.BooleanOptionalAction, default=None,
                        help="Recheck alignment just above the studs")
    parser.add_argument("--wrist-align", action="store_true",
                        help="Enable wrist alignment (default with RGB final descent alignment)")
    parser.add_argument("--wrist-pair", action=argparse.BooleanOptionalAction, default=None,
                        help="Use two face-on wrist views (default); combine --no-wrist-pair with "
                             "--wrist-align for the diagonal view")
    parser.add_argument("--grip-attempts", type=int, default=1,
                        help="Limit checked grip trials using the same camera feedback")
    parser.add_argument("--pose-fit", choices=("bounds", "contour", "auto"),
                        help="Fit RGB contours or try both fits in separate workcells")
    args = parser.parse_args()
    if args.rework_top and not ((args.visual_pickup and args.visual_align) or args.drop_demo):
        parser.error("--rework-top requires --visual-pickup and --visual-align")
    if args.guard_seating and not (args.visual_align or args.drop_demo):
        parser.error("--guard-seating requires --visual-align")
    if args.spare_stock and not ((args.visual_pickup and args.visual_align) or args.drop_demo):
        parser.error("--spare-stock requires --visual-pickup and --visual-align")
    try:
        if args.target:
            target = Target.loads(args.target.read_text(encoding="utf8"))
        elif args.vision_only_seating:
            from perception.silhouette import recover_silhouette

            source, _ = build_scene("single", shared_workcell=True)
            frames = capture(source, names=WORKCELL_VIEWS)
            target = recover_silhouette([view.camera for view in frames], [view.rgb for view in frames])
        else:
            source, _ = build_scene("single-flat" if args.drop_demo else "single")
            target, _ = recover(capture(source))
        directory = args.record_cameras or args.replay_cameras
        if directory and not args.vision_only_seating:
            parser.error("Camera checkpoint traces require --vision-only-seating")
        checkpoints = CameraCheckpoints(directory, replay=bool(args.replay_cameras)) if directory else None
        trial = run(target, images=args.images, visual_align=args.visual_align or args.drop_demo,
                    visual_pickup=args.visual_pickup or args.drop_demo, close_align=args.close_align,
                    grip_attempts=args.grip_attempts, pose_fit=args.pose_fit,
                    held_camera_rig=args.held_camera_rig, final_align=args.final_align,
                    viewer=args.viewer, wrist_align=args.wrist_align, wrist_pair=args.wrist_pair,
                    measure_tilt=args.measure_tilt, guard_tilt=args.guard_tilt, inject_drop=args.drop_demo,
                    rework_top=args.rework_top, guard_seating=args.guard_seating,
                    spare_stock=args.spare_stock, vision_only_seating=args.vision_only_seating, checkpoint_path=(
                        args.images / "recovery-checkpoint.json" if args.images else None),
                    camera_checkpoints=checkpoints)
    except ViewerClosed:
        print("MuJoCo viewer closed.")
        return
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    result = "Replica visually verified" if args.vision_only_seating else "Replica verified"
    print(f"{result} at {trial.error_mm:.3f} mm and {trial.angle_deg:.3f} deg")


if __name__ == "__main__":
    main()
