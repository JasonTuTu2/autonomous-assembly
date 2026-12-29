"""Read calibrated phone, webcam or recorded RGB feeds without an arm."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
from pathlib import Path
import subprocess
import tempfile
from threading import Event, Lock, Thread
from time import monotonic, sleep
import tkinter as tk
from tkinter import ttk

import cv2
import imageio_ffmpeg
import numpy as np

from perception.calibration import rectifier
from perception.camera import FIXED_CAMERA_ROLES, WRIST_CAMERA_ROLE, Camera, Frame, validate_pair
from perception.camera_recording import save_capture
from perception.stream import FrameStream
from planning.structure import frame


CAMERA_ROLES = (*FIXED_CAMERA_ROLES, WRIST_CAMERA_ROLE)


class DShowCapture:
    """Capture an exact Windows DirectShow device name through bundled FFmpeg."""

    def __init__(self, name, width, height):
        self.width = width
        self.height = height
        self.frame_size = width*height*3
        fixed_size = name == "USB Camera"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
            "-f", "dshow",
        ]
        if fixed_size:
            command += ["-video_size", f"{width}x{height}"]
        command += ["-i", f"video={name}"]
        if not fixed_size:
            command += ["-vf", f"scale={width}:{height}"]
        command += ["-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
        self.process = subprocess.Popen([
            *command
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.cached = None

    def isOpened(self):
        return self.process.poll() is None

    def read(self):
        if self.cached is not None:
            cached, self.cached = self.cached, None
            return True, cached
        chunks = []
        remaining = self.frame_size
        while remaining:
            chunk = self.process.stdout.read(remaining)
            if not chunk:
                error = self.process.stderr.read().decode("utf8", errors="replace").strip()
                if error:
                    raise RuntimeError(error)
                return False, None
            chunks.append(chunk)
            remaining -= len(chunk)
        return True, np.frombuffer(b"".join(chunks), dtype=np.uint8).reshape(
            self.height, self.width, 3)

    def interrupt(self):
        if self.process.poll() is None:
            self.process.terminate()

    def release(self):
        self.interrupt()
        if self.process.poll() is None:
            try:
                self.process.wait(.25)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        self.process.stderr.close()


class StaticCapture:
    def __init__(self):
        self.rgb = None

    def read(self):
        return self.rgb is not None, self.rgb


class DShowRigCapture:
    """Open the three fixed DirectShow cameras in one FFmpeg process."""

    def __init__(self, sources):
        self.width = 640
        self.height = 480
        self.frame_size = 3*self.width*self.height*3
        with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as output:
            self.path = Path(output.name)
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error"]
        for name in ("overhead", "oblique", "opposite"):
            command += ["-f", "dshow", "-i", f"video={sources[name]}"]
        command += [
            "-filter_complex",
            "[0:v]scale=640:480[v0];[1:v]scale=640:480[v1];"
            "[2:v]scale=640:480[v2];[v0][v1][v2]hstack=inputs=3[out]",
            "-map", "[out]", "-frames:v", "1", "-pix_fmt", "bgr24",
            "-y", "-f", "rawvideo", str(self.path),
        ]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read(self):
        code = self.process.wait()
        if code:
            error = self.process.stderr.read().decode("utf8", errors="replace").strip()
            if error:
                raise RuntimeError(error)
            raise RuntimeError(f"Combined camera capture exited with code {code}")
        data = self.path.read_bytes()
        if len(data) != self.frame_size:
            raise RuntimeError(f"Combined camera capture returned {len(data)} bytes")
        raw = np.frombuffer(data, dtype=np.uint8).reshape(self.height, -1, 3)
        return {
            "overhead": raw[:, :self.width].copy(),
            "oblique": raw[:, self.width:2*self.width].copy(),
            "opposite": raw[:, 2*self.width:].copy(),
        }

    def release(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(.25)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        self.process.stderr.close()
        self.path.unlink(missing_ok=True)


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

    def decode(self, capture, *, raw=False):
        if raw:
            camera = Camera(self.name, self.calibration["width"], self.calibration["height"],
                            self.calibration["matrix"][0][0], self.mount_from_camera[:3, 3],
                            self.mount_from_camera[:3, :3])
        else:
            camera, rectify = rectifier(self.calibration, self.name, self.mount_from_camera[:3, 3],
                                        self.mount_from_camera[:3, :3])

        def read(stamp):
            ok, bgr = capture.read()
            received = monotonic() if stamp is None else stamp
            if not ok:
                raise RuntimeError(f"No frame from {self.name}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return Frame(camera, rgb if raw else rectify(rgb), received)

        return read

    def open(self, *, recorded=False, probe=True):
        if isinstance(self.source, str) and self.source.startswith("dshow:") and not recorded:
            name = self.source.removeprefix("dshow:")
            capture = DShowCapture(name, self.calibration["width"], self.calibration["height"])
            if not probe:
                return capture
            try:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot read {self.name}")
            except (OSError, RuntimeError):
                capture.release()
                raise
            capture.cached = frame
        elif isinstance(self.source, str) and "://" in self.source and not recorded:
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
        if isinstance(source, str) and "://" not in source and not source.startswith("dshow:"):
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
    def __init__(self, inputs, tool_pose=None, *, preview_window=False, raw=False):
        self.inputs = tuple(inputs)
        self.tool_pose = tool_pose
        self.stream = FrameStream((item.name for item in self.inputs),
                                  max_age_s=1. if preview_window else .15)
        self.stop = Event()
        self.workers = []
        self.errors = {}
        self.direct = {}
        self.decoders = {}
        self.rig = None
        self.rig_captures = {}
        self.preview_window = preview_window
        self.raw = raw
        self.preview_lock = Lock()
        self.preview_captures = {}
        self.preview = (not preview_window and all(
            isinstance(item.source, str) and item.source.startswith("dshow:")
            for item in self.inputs))

    def __enter__(self):
        if self.preview:
            return self
        ordered = sorted(self.inputs, key=lambda item: (
            0 if item.name == WRIST_CAMERA_ROLE else
            1 if item.name == "opposite" else
            2 if item.name == "oblique" else
            3
        ))
        if self.preview_window:
            for index, item in enumerate(ordered):
                worker = Thread(target=self._sample, args=(item, index*.5),
                                name=item.name, daemon=True)
                worker.start()
                self.workers.append(worker)
            return self
        for item in ordered:
            if isinstance(item.source, str) and item.source.startswith("dshow:"):
                for attempt in range(4):
                    try:
                        capture = item.open()
                        break
                    except RuntimeError:
                        if attempt == 3:
                            self.errors[item.name] = RuntimeError(
                                f"Cannot open {item.name} after four DirectShow attempts")
                            break
                        sleep(.25)
                if item.name in self.errors:
                    continue
                self.direct[item.name] = capture
                self.decoders[item.name] = item.decode(capture)
        for item in self.inputs:
            if item.name in self.direct:
                continue
            worker = Thread(target=self._sample, args=(item,), name=item.name, daemon=True)
            worker.start()
            self.workers.append(worker)
        return self

    def _sample(self, item, delay=0.):
        self.stop.wait(delay)
        last_stamp = None
        while not self.stop.is_set():
            capture = None
            try:
                capture = item.open(probe=not self.preview_window)
                if self.preview_window and isinstance(capture, DShowCapture):
                    with self.preview_lock:
                        if self.stop.is_set():
                            return
                        self.preview_captures[item.name] = capture
                self.errors.pop(item.name, None)
                read = item.decode(capture, raw=self.raw)
                while not self.stop.is_set():
                    frame = read(None)
                    # Buffered frames can arrive within the same Windows clock tick.
                    if frame.captured_s == last_stamp:
                        continue
                    self.stream.submit(frame, now_s=monotonic())
                    last_stamp = frame.captured_s
            except (cv2.error, KeyError, OSError, RuntimeError, ValueError) as exc:
                self.errors[item.name] = exc
            finally:
                if capture is not None:
                    with self.preview_lock:
                        self.preview_captures.pop(item.name, None)
                    capture.release()
            self.stop.wait(.25)
        self.errors.pop(item.name, None)

    def __exit__(self, *_exc):
        self.stop.set()
        with self.preview_lock:
            for capture in self.preview_captures.values():
                capture.interrupt()
        for worker in self.workers:
            worker.join(.25)
        for capture in self.direct.values():
            capture.release()
        if self.rig is not None:
            self.rig.release()

    def read(self, names):
        names = tuple(names)
        for name in names:
            if name in self.errors:
                raise RuntimeError(f"Camera {name} stopped") from self.errors[name]
        if self.preview and all(name in {item.name for item in self.inputs} for name in names):
            frames = []
            items = {item.name: item for item in self.inputs}
            for name in names:
                capture = items[name].open()
                try:
                    frames.append(items[name].decode(capture)(None))
                finally:
                    capture.release()
            validate_pair(frames, max_skew_s=5.)
            return plate_frames(frames, self.tool_pose)
        if self.preview_window:
            if self.raw:
                return self.stream.read(now_s=monotonic(), names=names)
            return plate_frames(self.stream.read(now_s=monotonic(), names=names), self.tool_pose)
        if all(name in self.direct for name in names):
            now_s = monotonic()
            frames = tuple(self.decoders[name](None) for name in names)
            validate_pair(frames, now_s=now_s)
            return plate_frames(frames, self.tool_pose)
        if self.rig is not None and all(name in self.rig_captures for name in names):
            raw = self.rig.read()
            if raw is None:
                raise RuntimeError("No frame from the three fixed cameras")
            now_s = monotonic()
            for name in names:
                self.rig_captures[name].rgb = raw[name]
            frames = tuple(self.decoders[name](None) for name in names)
            validate_pair(frames, now_s=now_s)
            return plate_frames(frames, self.tool_pose)
        return plate_frames(self.stream.read(now_s=monotonic(), names=names), self.tool_pose)


def preview_window(inputs, tool_pose=None, *, calibration_dir=None):
    """Show the configured fixed and optional wrist feeds in Tkinter."""
    root = tk.Tk()
    root.title("Autonomous assembly · camera preview")
    root.geometry("1280x520")
    status = ttk.Label(root, text="Starting cameras...")
    status.pack(fill="x", padx=8, pady=4)
    panels = []
    roles = tuple(item.name for item in inputs)
    if calibration_dir is not None:
        controls = ttk.Frame(root)
        controls.pack(fill="x", padx=8, pady=4)
        capture_status = ttk.Label(controls)
        capture_status.pack(side="right")

        def save_chart(*_event):
            try:
                # The chart is held still. The feeds can arrive at different times.
                frames = [rig.read((role,))[0] for role in roles]
                directory = save_calibration_frames(calibration_dir, frames)
                capture_status.configure(text=f"Saved {directory.name}")
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                capture_status.configure(text=f"Capture failed: {exc}")

        ttk.Button(controls, text="Save chart pose (C)", command=save_chart).pack(side="left")
        root.bind("<KeyPress-c>", save_chart)
        root.bind("<KeyPress-C>", save_chart)
    for name in roles:
        frame = ttk.LabelFrame(root, text=name)
        frame.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        panel = tk.Label(frame)
        panel.pack(fill="both", expand=True)
        panels.append(panel)
    images = [None]*len(roles)
    stopped = False

    def close():
        nonlocal stopped
        stopped = True
        root.destroy()

    def ppm(rgb):
        rgb = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
        header = f"P6\n320 240\n255\n".encode("ascii")
        return header + rgb.tobytes()

    def update():
        nonlocal images
        if stopped:
            return
        waiting = []
        for index, role in enumerate(roles):
            try:
                frame = rig.read((role,))[0]
                images[index] = tk.PhotoImage(data=ppm(frame.rgb), format="PPM")
                panels[index].configure(image=images[index])
            except (RuntimeError, ValueError) as exc:
                waiting.append(f"{role}: {exc}")
        status.configure(text=("Live · close the window to stop" if not waiting else
                               "Waiting · " + " | ".join(waiting)))
        root.after(100, update)

    root.protocol("WM_DELETE_WINDOW", close)
    with LiveCameraInputs(inputs, tool_pose, preview_window=True, raw=calibration_dir is not None) as rig:
        root.after(0, update)
        root.mainloop()


def save_calibration_frames(root, frames):
    """Save each full-resolution, unrectified observation as a PNG."""
    root.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        directory = root / f"pose-{index:03d}"
        try:
            directory.mkdir()
            break
        except FileExistsError:
            index += 1
    for frame in frames:
        path = directory / f"{frame.camera.name}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {path}")
    return directory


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
    parser.add_argument("--preview-window", action="store_true",
                        help="Preview the fixed cameras and optional wrist camera")
    parser.add_argument("--calibration-dir", type=Path, help="Preview and save raw fixed-camera chart poses")
    parser.add_argument("--wrist-only", action="store_true", help="Capture only the wrist camera for calibration")
    args = parser.parse_args()
    try:
        if args.wrist_only and args.calibration_dir is None:
            parser.error("--wrist-only requires --calibration-dir")
        if args.calibration_dir is not None and (args.recorded or args.scan_dir or args.plate_from_tool):
            parser.error("--calibration-dir needs live cameras and saves raw images only")
        inputs = load_inputs(args.config)
        tool_pose = None
        if args.plate_from_tool:
            stationary = rigid_transform(json.loads(args.plate_from_tool.read_text(encoding="utf8")))
            tool_pose = lambda _stamp: stationary
            if WRIST_CAMERA_ROLE not in {item.name for item in inputs}:
                raise ValueError("A tool pose requires a configured wrist camera")
        names = CAMERA_ROLES if tool_pose is not None else FIXED_CAMERA_ROLES
        if args.calibration_dir is not None:
            names = (WRIST_CAMERA_ROLE,) if args.wrist_only else FIXED_CAMERA_ROLES
            if args.wrist_only and WRIST_CAMERA_ROLE not in {item.name for item in inputs}:
                raise ValueError("Configure the wrist camera before capturing its chart poses")
        elif args.preview_window and WRIST_CAMERA_ROLE in {item.name for item in inputs}:
            names = CAMERA_ROLES
            tool_pose = lambda _stamp: np.eye(4)
        inputs = tuple(item for item in inputs if item.name in names)
        if args.recorded:
            with RecordedCameraInputs(inputs, tool_pose) as rig:
                frames = rig.read_at(args.at, names)
        else:
            if args.preview_window or args.calibration_dir is not None:
                preview_window(inputs, tool_pose, calibration_dir=args.calibration_dir)
                return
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
                save_capture(output, (view for view in frames if view.camera.name in FIXED_CAMERA_ROLES),
                             max_skew_s=5.)
    except (cv2.error, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
