import json
from threading import Event
from time import monotonic, sleep

import cv2
import numpy as np
import pytest

from perception.calibration import mount_from_checkerboard
from perception.camera import FIXED_CAMERA_ROLES, WRIST_CAMERA_ROLE, Camera, Frame
from perception.camera_recording import CameraCheckpoints, load_capture, save_capture
from perception.camera_sources import (LiveCameraInputs, RecordedCameraInputs, load_inputs,
                                       save_calibration_frames)
from robotics.assembly import Assembly
from robotics.joint_io import JOINT_NAMES
from robotics import so101
from robotics.so101 import DryRunBus, JointCalibration, RADIANS_PER_TICK, SO101JointIO


def test_so101_reads_signed_angles_and_checks_raw_commands():
    calibration = {name: JointCalibration(i, 2048, -1 if i == 2 else 1, 1024, 3072)
                   for i, name in enumerate(JOINT_NAMES, 1)}
    bus = DryRunBus(calibration)
    arm = SO101JointIO(bus, calibration)
    bus.raw[JOINT_NAMES[1]] += 12
    assert arm.positions[1] == pytest.approx(-12*RADIANS_PER_TICK)
    with pytest.raises(RuntimeError, match="read-only"):
        arm.write_targets(arm.positions)
    assert not bus.writes

    arm = SO101JointIO(bus, calibration, allow_motion=True)
    goal = np.array([5, -8, 4, 0, 0, 0])*RADIANS_PER_TICK
    arm.write_targets(goal)
    assert bus.writes[-1][JOINT_NAMES[1]] == 2056
    np.testing.assert_allclose(arm.positions, goal)
    with pytest.raises(ValueError, match="travel"):
        arm.write_targets(np.full(6, 10.))
    with pytest.raises(ValueError, match="too far"):
        arm.write_targets(np.full(6, .5))
    bus.raw.pop("gripper")
    with pytest.raises(RuntimeError, match="Incomplete"):
        arm.write_targets(goal)
    assert len(bus.writes) == 1


def test_motion_probe_has_independent_joint_io():
    live = Assembly()
    probe = live.motion_probe()
    before = live.robot.joints.targets
    probe.robot.joints.write_targets(before+.02)
    np.testing.assert_array_equal(live.robot.joints.targets, before)
    np.testing.assert_allclose(probe.robot.joints.targets, before+.02)


def test_serial_cli_raw_probe_never_commands_the_arm(monkeypatch, capsys):
    calibration = {name: JointCalibration(index, 2048, 1, 1024, 3072)
                   for index, name in enumerate(JOINT_NAMES, 1)}
    bus = DryRunBus(calibration)
    calls = []

    def open_bus(port, ids):
        calls.append((port, tuple(ids)))
        return bus

    monkeypatch.setattr(so101, "lerobot_bus", open_bus)
    monkeypatch.setattr(bus, "connect", lambda: calls.append("connected"), raising=False)
    monkeypatch.setattr(bus, "disconnect", lambda *, disable_torque: calls.append(disable_torque), raising=False)
    monkeypatch.setattr("sys.argv", ["so101", "--read-port", "COM5"])
    so101.main()
    assert json.loads(capsys.readouterr().out)["encoder_ticks"]["gripper"] == 2048
    assert calls == [("COM5", (1, 2, 3, 4, 5, 6)), "connected", False]
    assert not bus.writes


def test_calibrated_local_videos_export_fixed_frames_and_transform_the_wrist(tmp_path):
    width, height = 64, 48
    video = tmp_path / "camera.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (width, height))
    assert writer.isOpened()
    try:
        for red in (170, 220):
            bgr = np.zeros((height, width, 3), dtype=np.uint8)
            bgr[..., 2] = red
            writer.write(bgr)
    finally:
        writer.release()
    calibration = {"width": width, "height": height, "matrix": [[80, 0, 31.5], [0, 80, 23.5], [0, 0, 1]],
                   "distortion": [0, 0, 0, 0, 0]}
    (tmp_path / "lens.json").write_text(json.dumps(calibration))
    names = (*FIXED_CAMERA_ROLES, WRIST_CAMERA_ROLE)
    config = tmp_path / "cameras.json"
    config.write_text(json.dumps({name: {"source": video.name, "intrinsics": "lens.json",
                                       ("tool_from_camera" if name == WRIST_CAMERA_ROLE else "plate_from_camera"):
                                       np.eye(4).tolist()}
                                  for name in names}))
    tool = np.eye(4)
    tool[:3, 3] = [.1, .2, .3]
    times = []

    def tool_pose(stamp):
        times.append(stamp)
        return tool

    with RecordedCameraInputs(load_inputs(config), tool_pose) as rig:
        frames = rig.read_at(1/30, names)
        assert times == [pytest.approx(1/30)]
        np.testing.assert_allclose(frames[-1].camera.center, tool[:3, 3])
        assert frames[0].rgb[10, 10, 0] > 200
        with pytest.raises(ValueError, match="backwards"):
            rig.read_at(0., names)
    path = tmp_path / "capture.npz"
    save_capture(path, frames[:3])
    loaded = load_capture(path)
    assert tuple(view.camera.name for view in loaded) == FIXED_CAMERA_ROLES
    np.testing.assert_array_equal(loaded[0].rgb, frames[0].rgb)


def test_live_preview_reads_healthy_camera_while_another_read_is_blocked():
    blocked = Event()
    unblock = Event()

    class Input:
        def __init__(self, name):
            self.name = name

        def open(self, *, probe):
            assert not probe
            return self

        def decode(self, capture, *, raw):
            camera = Camera(self.name, 8, 6, 10., np.zeros(3), np.eye(3))

            def read(_stamp):
                if self.name == "opposite":
                    blocked.set()
                    unblock.wait(5.)
                sleep(.01)
                return Frame(camera, np.zeros((6, 8, 3), dtype=np.uint8), monotonic())

            return read

        def release(self):
            pass

    with LiveCameraInputs((Input("opposite"), Input("overhead")), preview_window=True) as rig:
        try:
            assert blocked.wait(2.)
            deadline = monotonic() + 3.
            while True:
                try:
                    view, = rig.read(("overhead",))
                    break
                except ValueError:
                    if monotonic() >= deadline:
                        raise
                    sleep(.01)
            assert view.camera.name == "overhead"
        finally:
            unblock.set()


def test_calibration_snapshots_preserve_raw_pixels_and_earlier_poses(tmp_path):
    camera = Camera("overhead", 8, 6, 10., np.zeros(3), np.eye(3))
    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    rgb[4, 6] = [207, 93, 12]
    first = save_calibration_frames(tmp_path, [Frame(camera, rgb, 1.)])
    second = save_calibration_frames(tmp_path, [Frame(camera, 255-rgb, 2.)])
    assert first.name == "pose-001"
    assert second.name == "pose-002"
    for directory, expected in ((first, rgb), (second, 255-rgb)):
        bgr = cv2.imread(str(directory / "overhead.png"))
        np.testing.assert_array_equal(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), expected)


def test_checkpoint_trace_replays_frames_without_rendering(tmp_path):
    names = FIXED_CAMERA_ROLES
    frames = tuple(Frame(Camera(name, 8, 6, 10., np.zeros(3), np.eye(3)),
                         np.zeros((6, 8, 3), dtype=np.uint8), 1.) for name in names)
    directory = tmp_path / "trace"
    CameraCheckpoints(directory).capture(1., names, lambda: frames)
    replay = CameraCheckpoints(directory, replay=True)
    with pytest.raises(RuntimeError, match="disagrees"):
        replay.capture(1.1, names, lambda: pytest.fail("Unexpected live capture"))
    result = replay.capture(1., names, lambda: pytest.fail("Unexpected live capture"))
    np.testing.assert_array_equal(result[0].rgb, frames[0].rgb)
    replay.finish()


def test_mount_calibration_solves_checkerboard_with_known_scale(tmp_path):
    square_px = 48
    pattern = (8, 6)
    chart = np.full((480, 640), 255, dtype=np.uint8)
    for y in range(pattern[1]+1):
        for x in range(pattern[0]+1):
            if (x+y) % 2 == 0:
                top, left = 72+y*square_px, 104+x*square_px
                chart[top:top+square_px, left:left+square_px] = 0
    path = tmp_path / "mount.png"
    assert cv2.imwrite(str(path), chart)
    calibration = {"width": 640, "height": 480, "matrix": [[600, 0, 319.5], [0, 600, 239.5], [0, 0, 1]],
                   "distortion": [0, 0, 0, 0, 0]}
    pose, rms = mount_from_checkerboard(path, calibration, pattern, .008, np.eye(4))
    assert rms < .1
    assert abs(pose[2, 3]) == pytest.approx(.100, abs=.001)
