"""Read calibrated phone, webcam or recorded RGB feeds without an arm."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import cv2
import numpy as np

from perception.calibration import rectifier
from perception.camera import FIXED_CAMERA_ROLES, WRIST_CAMERA_ROLE, Frame, validate_pair
from perception.camera_recording import save_capture
from perception.stream import FrameStream
from planning.structure import frame


CAMERA_ROLES = (*FIXED_CAMERA_ROLES, WRIST_CAMERA_ROLE)


def rigid_transform(value):
    pose = np.asarray(value, dtype=float)
    if pose.shape != (4, 4) or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError("Expected a 4x4 rigid transform")
    return frame(pose[:3, 3], pose[:3, :3])


@dataclass(frozen=True)
class CameraInput:
    name: str
    source: int | str
    calibration: dict
    mount_from_camera: np.ndarray

    def decode(self, capture):
        camera, rectify = rectifier(self.calibration, self.name, self.mount_from_camera[:3, 3],
                                    self.mount_from_camera[:3, :3])

        def read(stamp):
            ok, bgr = capture.read()
            received = monotonic() if stamp is None else stamp
            if not ok:
                raise RuntimeError(f"No frame from {self.name}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return Frame(camera, rectify(rgb), received)

        return read

    def open(self, *, recorded=False):
        if isinstance(self.source, str) and "://" in self.source and not recorded:
            capture = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 750])
        else:
            capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot open {self.name}")
        if isinstance(self.source, int):
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.calibration["width"])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.calibration["height"])
        return capture


def load_inputs(path):
    rows = json.loads(path.read_text(encoding="utf8"))
    if not set(FIXED_CAMERA_ROLES) <= rows.keys() <= set(CAMERA_ROLES):
        raise ValueError("Configure the three fixed cameras and optionally the gripper-gap camera")
    inputs = []
    for name in CAMERA_ROLES:
        if name not in rows:
            continue
        row = rows[name]
        source = row["source"]
        if type(source) is not int and not isinstance(source, str):
            raise ValueError(f"Invalid video source for {name}")
        if isinstance(source, str) and "://" not in source:
            source = str(path.parent / source)
        calibration = json.loads((path.parent / row["intrinsics"]).read_text(encoding="utf8"))
        mount = "tool_from_camera" if name == WRIST_CAMERA_ROLE else "plate_from_camera"
        inputs.append(CameraInput(name, source, calibration, rigid_transform(row[mount])))
    return tuple(inputs)


def plate_frames(frames, tool_pose):
    """A wrist frame uses the tool pose at its own capture time."""
    output = []
    for observation in frames:
        camera = observation.camera
        if camera.name == WRIST_CAMERA_ROLE:
            if tool_pose is None:
                raise ValueError("The wrist camera needs a timestamped plate-from-tool pose")
            transform = rigid_transform(tool_pose(observation.captured_s))
            camera = replace(camera, center=transform[:3, :3] @ camera.center + transform[:3, 3],
                             axes=transform[:3, :3] @ camera.axes)
        output.append(replace(observation, camera=camera))
    return tuple(output)


class LiveCameraInputs:
    def __init__(self, inputs, tool_pose=None):
        self.inputs = tuple(inputs)
        self.tool_pose = tool_pose
        self.stream = FrameStream(item.name for item in self.inputs)
        self.stop = Event()
        self.workers = []
        self.errors = {}

    def __enter__(self):
        for item in self.inputs:
            worker = Thread(target=self._sample, args=(item,), name=item.name, daemon=True)
            worker.start()
            self.workers.append(worker)
        return self

    def _sample(self, item):
        try:
            with ExitStack() as stack:
                capture = item.open()
                stack.callback(capture.release)
                read = item.decode(capture)
                while not self.stop.is_set():
                    self.stream.submit(read(None), now_s=monotonic())
        except (cv2.error, KeyError, OSError, RuntimeError, ValueError) as exc:
            self.errors[item.name] = exc

    def __exit__(self, *_exc):
        self.stop.set()
        for worker in self.workers:
            worker.join(.25)

    def read(self, names):
        names = tuple(names)
        for name in names:
            if name in self.errors:
                raise RuntimeError(f"Camera {name} stopped") from self.errors[name]
        return plate_frames(self.stream.read(now_s=monotonic(), names=names), self.tool_pose)


class RecordedCameraInputs:
    """Read videos on a shared timebase. Frame zero must be synchronized."""

    def __init__(self, inputs, tool_pose=None):
        self.inputs = tuple(inputs)
        self.tool_pose = tool_pose
        self.stack = ExitStack()
        self.readers = {}
        self.latest = {}

    def __enter__(self):
        with ExitStack() as stack:
            for item in self.inputs:
                if not isinstance(item.source, str) or "://" in item.source:
                    raise ValueError("Recorded replay needs local video files")
                capture = item.open(recorded=True)
                stack.callback(capture.release)
                fps = capture.get(cv2.CAP_PROP_FPS)
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError(f"Missing video frame rate for {item.name}")
                self.readers[item.name] = (capture, item.decode(capture), fps)
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.stack.__exit__(*exc)

    def read_at(self, seconds, names):
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Recorded time must be finite and nonnegative")
        frames = []
        for name in names:
            capture, read, fps = self.readers[name]
            index = int(np.floor(seconds*fps + 1e-7))
            previous, view = self.latest.get(name, (-1, None))
            if index < previous:
                raise ValueError("Recorded input cannot step backwards")
            if index > previous:
                for _ in range(previous+1, index):
                    if not capture.grab():
                        raise RuntimeError(f"Recording ended for {name}")
                view = read(index/fps)
                self.latest[name] = index, view
            frames.append(view)
        validate_pair(frames, now_s=seconds)
        return plate_frames(frames, self.tool_pose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--recorded", action="store_true", help="Read synchronized local videos")
    parser.add_argument("--at", type=float, default=0., help="Time in seconds for recorded input")
    parser.add_argument("--plate-from-tool", type=Path, help="Measured transform for a stationary wrist check")
    parser.add_argument("--scan-dir", type=Path, help="Write the three fixed frames for the existing scanner")
    args = parser.parse_args()
    try:
        inputs = load_inputs(args.config)
        tool_pose = None
        if args.plate_from_tool:
            stationary = rigid_transform(json.loads(args.plate_from_tool.read_text(encoding="utf8")))
            tool_pose = lambda _stamp: stationary
            if WRIST_CAMERA_ROLE not in {item.name for item in inputs}:
                raise ValueError("A tool pose requires a configured wrist camera")
        names = CAMERA_ROLES if tool_pose is not None else FIXED_CAMERA_ROLES
        inputs = tuple(item for item in inputs if item.name in names)
        if args.recorded:
            with RecordedCameraInputs(inputs, tool_pose) as rig:
                frames = rig.read_at(args.at, names)
        else:
            with LiveCameraInputs(inputs, tool_pose) as rig:
                deadline = monotonic()+6.
                while True:
                    try:
                        frames = rig.read(names)
                        break
                    except ValueError as exc:
                        if monotonic() >= deadline:
                            raise ValueError(f"No fresh, synchronized camera set. {exc}") from exc
                        sleep(.03)
        for view in frames:
            print(f"{view.camera.name}: {view.camera.width}x{view.camera.height} at {view.captured_s:.3f} s")
        if args.scan_dir:
            args.scan_dir.mkdir(parents=True, exist_ok=True)
            with (args.scan_dir / "capture.npz").open("xb") as output:
                save_capture(output, (view for view in frames if view.camera.name in FIXED_CAMERA_ROLES))
    except (cv2.error, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
