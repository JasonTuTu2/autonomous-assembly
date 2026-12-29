# Autonomous assembly camera handoff

Date: 2026-12-29

## Current project

- Project: `C:\Documents\Projects\autonomous-assembly`
- Git branch: `main`
- Remote: `https://github.com/JasonTuTu2/autonomous-assembly.git`
- HEAD at handoff: `6cc90d8` — `Show camera mounts in the simulator overview`
- Git metadata was restored after the folder rename attempt.
- Current working changes are camera preview/configuration work, not committed.

## What was accomplished

### Windows camera capture

The project now supports exact Windows DirectShow device names with bundled FFmpeg:

- `dshow:Android Webcam` — Pixel 6a Android Webcam
- `dshow:Camo` — iPhone through Camo Studio
- `dshow:USB Camera` — webcam

The `imageio-ffmpeg` dependency is in `requirements.txt`.

DirectShow capture was tested:

- Pixel `Android Webcam`: valid 640×480 frame
- Camo: valid 640×480 frame
- USB Camera: valid 640×480 frame
- All three direct captures tested together

Windows Camera app must be closed before using `dshow:USB Camera`.
Camo Studio must remain running for `dshow:Camo`.

### Pi 5 + IMX219

The Pi stream is:

```text
rtsp://192.168.12.24:8554/cam
```

The stream is H264, 1920×1080, 30 FPS.

Windows OpenCV/FFmpeg successfully opened the URL and read a 1920×1080 frame.

The Pi is configured as the optional fourth camera role:

```text
gripper-gap-camera
```

It is currently configured in `cameras.json` with:

- Source: `rtsp://192.168.12.24:8554/cam`
- Intrinsics: `pi-preview-lens.json`
- Mount: identity `tool_from_camera`

### Preview window

`perception/camera_sources.py` now has:

```text
--preview-window
```

The window has four panels:

1. `overhead` — Pixel 6a
2. `oblique` — iPhone through Camo
3. `opposite` — webcam
4. `gripper-gap-camera` — Pi 5 IMX219 RTSP

The window update reads each panel independently. DirectShow opens retry. RTSP worker reconnects after disconnects. A failed panel shows a waiting/error status instead of stopping the entire window.

The current preview command remained running for more than 30 seconds after the tolerant preview changes. The window process was stopped by the test harness.

## Full command

Run from any PowerShell location:

```powershell
Set-Location 'C:\Documents\Projects\autonomous-assembly'; & '.\.venv\Scripts\python.exe' -m perception.camera_sources 'C:\Documents\Projects\autonomous-assembly\cameras.json' --preview-window
```

Before running:

- Close Windows Camera app
- Keep Camo Studio running for the iPhone Camo source
- Keep the Pi 5 powered on and on the same LAN/subnet
- Confirm the Pi IP is still `192.168.12.24`

## Current files

Modified tracked files:

- `perception/camera_sources.py`
- `perception/camera_recording.py`
- `requirements.txt`
- `docs/hardware.md`
- `docs/phase4.md`

Untracked preview configuration:

- `cameras.json`
- `pixel-preview-lens.json`
- `iphone-preview-lens.json`
- `webcam-preview-lens.json`
- `pi-preview-lens.json`

Current `cameras.json` sources:

```json
{
  "overhead": "dshow:Android Webcam",
  "oblique": "dshow:Camo",
  "opposite": "dshow:USB Camera",
  "gripper-gap-camera": "rtsp://192.168.12.24:8554/cam"
}
```

## Preview-only limitations

The current preview configuration is not calibrated:

- Nominal 75° lens model for the three Windows cameras
- Nominal Pi lens model for 1920×1080
- Zero distortion
- Identity `plate_from_camera` matrices
- Identity `tool_from_camera` matrix
- Sequential capture, not synchronized
- Pi RTSP timestamps are host receipt timestamps

Do not use the current preview configuration for real scanner/controller geometry.

## Known issues

### Pixel DirectShow graph conflict

Windows DirectShow intermittently rejects the Pixel `Android Webcam` graph when Camo and USB Camera are also active.

Symptoms:

- `Could not run graph`
- `Error opening input file video=Android Webcam`
- Preview window opens but Pixel panel waits/errors
- Direct capture may succeed in a separate test but fail during all-camera startup

Current code retries DirectShow open attempts and opens USB Camera first, Camo second, Pixel last.

The current reliable direct test was:

- Pixel standalone: valid frame
- Camo standalone: valid frame
- USB Camera standalone: valid frame
- All three direct captures together: valid frames at one point

All-camera reliability remains intermittent.

### USB Camera exclusive access

Windows Camera app holds `USB Camera` exclusively.

Close Windows Camera app before running the preview.

### RTSP worker behavior

The Pi RTSP URL direct test succeeds:

```text
opened True
read True
shape (1080, 1920, 3)
```

The RTSP worker reconnects after disconnect. The preview may briefly show:

```text
Waiting · gripper-gap-camera
```

The current preview is still choppy because:

- Tkinter updates are limited by camera decode and resize work
- RTSP H264 decode is CPU-intensive
- DirectShow graph startup can block/retry
- The Pi frame is 1920×1080 and is resized to 320×240 for display

### Stale UI text

The current window title/help still says “three camera preview” in some places.
The window now has four panels. Update:

- `preview_window` title
- `--preview-window` help text
- Any documentation referring to a three-camera preview

## Full assembly integration not done

The Pi stream is available in the preview, but it is not yet integrated into the physical camera-guided assembly controller.

Before full assembly use:

1. Calibrate the Pi IMX219 lens at 1920×1080.
2. Measure the Pi camera mount transform relative to the gripper/tool.
3. Replace identity `tool_from_camera`.
4. Measure timestamped physical tool-pose samples for each Pi frame.
5. Integrate `camera_sources`/RTSP frames into `simulation.vision_assembly`.
6. Integrate physical SO-101 command/readback execution.
7. Test moving-arm Pi capture latency and delivery delay.

The current `simulation.vision_assembly` camera path uses simulated camera capture and does not directly consume `camera_sources` RTSP frames.

## Next session starting point

1. Open `C:\Documents\Projects\autonomous-assembly`.
2. Run the full preview command.
3. If the window does not appear:
   - Close Windows Camera app.
   - Close Camo Studio temporarily to test DirectShow conflicts.
   - Reopen Camo Studio for iPhone.
   - Retest the Pi URL directly.
4. Continue the Pixel DirectShow reliability work.
5. Then calibrate/measure the Pi mount and integrate the Pi stream into the assembly controller.
