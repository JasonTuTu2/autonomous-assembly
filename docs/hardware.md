# Hardware bench setup

## Try the joint and camera paths without hardware

Run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m robotics.so101 --dry-run
.\.venv\Scripts\python.exe -m simulation.vision_assembly --vision-only-seating --record-cameras builds\camera-bench
.\.venv\Scripts\python.exe -m simulation.vision_assembly --vision-only-seating --replay-cameras builds\camera-bench
```

The first command sends a trajectory to a fake servo bus and reads back
its encoder counts. Add `--output builds\arm-trace.json` to keep every
raw command. The second and third commands use the same MuJoCo build.
Replay feeds the saved RGB frames to pickup, alignment, and verification
at the recorded times. Use the same target and simulation options for
both runs. Choose a new directory each time you record.

## Read the physical arm

Use the optional LeRobot Feetech dependencies when the follower is available.
[LeRobot SO-101 setup](https://huggingface.co/docs/lerobot/main/en/so101)

```powershell
.\.venv\Scripts\python.exe -m robotics.so101 --read-port COM5
.\.venv\Scripts\python.exe -m robotics.so101 --read-port COM5 --calibration arm.json
```

`arm.json` maps `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`,
`wrist_roll`, and `gripper` to rows with integer `motor_id`, `zero`,
`direction`, `minimum`, and `maximum`. Use measured raw encoder counts
for the zero and a non-wrapping travel interval. `direction` is `1` or
`-1` and aligns the encoder's sign with the simulation. Use the actual
COM port in place of `COM5`. The first command reads raw encoder counts
using the standard joint-order IDs `1` through `6`. Use `--motor-ids`
for a different assignment. The second command reads radians from the
measured map. Both leave the torque state alone. Physical assembly motion still needs
its own execution loop and hardware testing.

## Calibrate and read the cameras

Calibrate at the working resolution and locked focus. First collect
checkerboard images from several angles, then capture the board in its
known position in the workcell to calculate the mount transform.

```powershell
.\.venv\Scripts\python.exe -m perception.camera_sources cameras.json --calibration-dir builds\workcell-calibration\fixed
.\.venv\Scripts\python.exe -m perception.camera_sources cameras.json --calibration-dir builds\workcell-calibration\wrist --wrist-only
```

Run the fixed and wrist capture windows separately. Hold the chart still
and press **C** to save the full-resolution raw PNGs for one pose. Take
12–16 views from different angles, positions and distances. Keep the
whole pattern in frame. Measure the printed square spacing and use only
one square size per lens calibration. Capture the board's measured
mounting position separately from the lens views.

```powershell
.\.venv\Scripts\python.exe -m perception.calibration --images chart01.png chart02.png chart03.png chart04.png chart05.png chart06.png chart07.png chart08.png --pattern 8 6 --square-mm 8 --output overhead-lens.json
.\.venv\Scripts\python.exe -m perception.calibration --mount-image overhead-mounted.png --intrinsics overhead-lens.json --mount-from-board plate-from-board.json --pattern 8 6 --square-mm 8 --output plate-from-overhead.json
```

The board transform is a measured 4×4 matrix in metres, from the first
inner corner and the board's marked axes to the plate frame or tool
frame. Check the detected board orientation against that mark. Use
`--reverse-corners` when the detector starts at the opposite corner.
For the wrist, use a board whose pose relative to the tool is measured.

In `cameras.json`, create entries for `overhead`, `oblique`, and
`opposite`. Each has a `source`, an `intrinsics` path, and a
`plate_from_camera` matrix copied from its mount calibration output.
For example, an overhead entry has this shape, with the measured matrix
in place of `null`.

```json
{
  "overhead": {
    "source": 0,
    "intrinsics": "overhead-lens.json",
    "plate_from_camera": null
  }
}
```

`source` can be a webcam index, a phone stream URL supported by OpenCV,
a local video path, or `dshow:Exact Windows Device Name` for a named
Windows DirectShow camera. The exact name is shown by FFmpeg's
`-list_devices true -f dshow -i dummy`; for the Pixel 6a Android Webcam,
the name is `Android Webcam`. An optional `gripper-gap-camera` entry uses
`tool_from_camera` in place of `plate_from_camera`.

```powershell
.\.venv\Scripts\python.exe -m perception.camera_sources cameras.json --scan-dir builds\phone-scan
```

This exports the three fixed frames in the existing scanner format.
Use `--recorded --at 1.0` with local videos whose frame zero is synchronized.
For a stationary wrist check, supply `--plate-from-tool plate-from-tool.json`.
A moving wrist needs a measured tool pose at each frame's capture time.
Live OpenCV inputs use host receipt timestamps. Measure each phone's
delivery delay before using them to guide a moving arm. Scan export needs
the three fixed cameras at the same calibrated resolution.
