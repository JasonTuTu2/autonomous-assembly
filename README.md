# Autonomous LEGO assembly

SO-101 follower • Native Windows, Python 3.12 and MuJoCo.

## Learning guides

Start with the [code walkthrough](docs/learning/walkthrough.md) to follow a keypress
or a brick placement. The [math guide](docs/learning/math.md) works through the numbers.
Read the [decision log](docs/learning/decisions.md) for trade-offs and the
[development journal](docs/learning/journal.md) for failures and fixes.
Finish with the [interview questions](docs/learning/interview.md).

## Phase 3 · Plan from the finished target

    .\.venv\Scripts\python.exe main.py --editor

Build a target or press **=** to load your Phase 2 save. **5** previews a
structural order in the terminal and exports the unordered target to
`builds/phase3.json`. **4** independently plans the current target,
screens the arm path and opens the robot scene. Press **P** to start motion.
The original **.** shortcut still replays your manual order.

To recheck the exported target without opening a window, run

    .\.venv\Scripts\python.exe main.py --plan
    .\.venv\Scripts\python.exe main.py --check

Autonomous plans support one to five bricks. The arm uses five supply
positions and the central 8×8 studs. The first command checks support and
settling. The second adds sampled robot paths. Motion can still fail during execution.

### Watch the arm choose its grip

    .\.venv\Scripts\python.exe main.py --grip-demo

Press **P**. The planner gets two adjacent upright 2×4 bricks. It picks
the first across the 15.8 mm width and the second across the 31.8 mm length
to keep the jaws clear of the first brick. The console prints each choice.
The viewer shows the active grip. Editor **4** and `--check` use the same
planner. Structural **5** has no arm or grip decisions. Manual replay and
the original supplied orders default to width.

### Watch the arm recover a drop

    .\.venv\Scripts\python.exe main.py --drop-demo

Press **P**. During the first lift, an external torque opens the jaw for 30 ms.
Watch the brick fall, then follow the terminal as the arm inspects the supply
area, retreats and picks up the same brick. **R** resets the demonstration.
**X** cancels an assembly and requires a reset. Automatic retries are limited
to two per brick and four per build.
Try these additional simulations with **P** to start and **R** to reset.

| Command after `main.py` | What to watch |
| --- | --- |
| `--spin-demo` | An applied torque spins the dropped brick. The arm turns its wrist to pick it up. |
| `--obstacle-demo` | The arm pans around a fixed post before folding toward the pickup. |
| `--collapse-demo` | A checkpoint says a tower is complete. Both bricks are scattered. The arm surveys and rebuilds. |

See [Phase 3](docs/phase3.md) for recovery limits and [measured results](docs/benchmark.md).

## Phase 4 · Recover a layout from RGB

    .\.venv\Scripts\python.exe -m simulation.vision_demo --scene bridge

The demo settles a three-brick bridge in MuJoCo and recovers the unordered
layout from calibrated overhead and oblique RGB views. Omit `--scene bridge`
for two adjacent bricks, or add `--images builds/vision` to save the views.
See [Phase 4](docs/phase4.md) for the projection model, measurements and limits.

To generate paired training and held-out samples in a new directory:

    .\.venv\Scripts\python.exe -m simulation.vision_dataset builds/vision-dataset --seed 42

The [brick segmentation benchmark](docs/phase4.md#43--brick-instance-segmentation)
trains and compares Mask R-CNN and YOLO using the ROCm environment.

Build a layout and inspect the three camera images and YOLO masks:

    .\.venv\Scripts\python.exe -m simulation.live_vision

Press **6** to add a brick and **Enter** to place it. Press **V** to capture
the current views for YOLO. The scan opens in a separate window with the
three RGB images and their three mask overlays. After an accepted scan,
the same workcell view pulls back to
reveal the arm while the design bricks animate into their pickup slots.
The right panels switch to the two wrist views and the overhead view.
The default build rehearses the plan before showing it in motion. If
rehearsal fails, press **P** to watch the paused replay. Once the build
finishes, **Scan result** can reopen the preview and
**Back to design** restores the original editor. Each scan has a
`scan.log` and each attempted build has a `build.log`.
Add `--preview-only` to inspect scans without starting a build.

The default scan uses an overhead view and two opposing oblique views.
Use `--no-third-view` to scan with two cameras. Add
`--camera-guided` to run the RGB feedback controller on an accepted
scan. This controller starts automatically and shows where a build
stops if it cannot verify the replica.

If recovery needs operator input, **P** rechecks the paused build and
**S** moves an eligible brick to stock in simulation. Add
`--spare-stock` with `--camera-guided` to load a spare when a supply
slot is free. [Recovery controls and limits](docs/phase4.md#resume-a-paused-camera-guided-build)

Run the camera-driven single-brick assembly in native Windows:

    .\.venv\Scripts\python.exe -m simulation.vision_assembly --visual-pickup --visual-align --pose-fit auto --viewer

The window shows the moving arm and three live RGB camera views. Use the
dropdown above each view to switch cameras. In the workcell view,
left-drag to orbit, right-drag to pan, and scroll to zoom. Maximize the
window or press **F11** to enlarge both the workcell and the camera views.

Run `.\.venv\Scripts\python.exe -m simulation.vision_assembly --drop-demo`
to watch a simulated drop, two fresh RGB recovery captures, and a re-pick.

See [the live camera checks](docs/phase4.md#45--camera-driven-assembly) for
the learned target export and multi-brick replay results.

Replay seven simple layouts through the editor capture, three-view YOLO
scan, planner and camera-guided build with the configured WSL scanner:

    .\.venv\Scripts\python.exe -m benchmarks.simple_workflow

Each replay saves the editor design, scan preview and build log under
`builds/simple-workflow`, with a report of the results.

To rehearse seating and verification using camera observations instead of
force feedback, open the editor and press **V** after placing bricks:

    .\.venv\Scripts\python.exe -m simulation.live_vision --vision-only-seating

This mode shares the editor's overhead and two opposing oblique cameras
with the build, plus the diagonal gripper-gap camera. The fixed views cover
both the plate and the pickup tray. The viewer's camera menus offer these
four views during the build.

Pickup checks an upright brick and the visible clearance around its tray
slot before and after approach. It requires an occupied jaw position and
an RGB-confirmed lift before transfer. The rehearsal uses distinct brick
colors and a calibrated tray. Set the jaw angle ranges from measurements
when connecting a physical gripper.

To try a single brick without the editor or scanner:

    .\.venv\Scripts\python.exe -m simulation.vision_assembly --vision-only-seating

The arm makes a slow, depth-limited press and can unload and retry once
while still holding the brick. After release it requires two fresh RGB
observations of the pose, gaps and settling before continuing. The 4 N
simulated abort remains active independently. This mode runs in MuJoCo.
A physical build still needs the arm and camera connections and a tested
mechanical limit on the seating force.

[Hardware bench setup and camera replay](docs/hardware.md) explains how to
dry-run the SO-101 commands, check joint readback, and bring up the phone feeds.

## Build with the SO-101

    .\.venv\Scripts\python.exe main.py --assembly stack

Press **P** to run or pause, **R** to reset and **X** to stop.
During any robot build, press **9** for 4× playback and **9** again for 1×.
The viewer shows the selected speed. Reset restores 1×. Actual speed depends
on how quickly your computer can run the physics steps.
Replace `stack` with `single`, `rotated`, `step`, `tower` or `bridge`.
These are supplied construction orders. A terminal message reports each stage.

## Build your own target

    .\.venv\Scripts\python.exe main.py --editor

Try **6 → 7 → Enter**, then **6 → Enter** for a stack with both long axes along Y.
Press **-** to save, then **.** to open the robot scene and **P** to run.
The editor and robot share an 8×8 plate. Manual **.** replay keeps your
placement order and its three-brick limit. Use **4** for autonomous
planning with up to five bricks.

A **Space** drop can be saved and planned once it settles upright on the
grid with support. The connected count shows physical bonds. It can be
lower than the placed count. **Delete** removes the selected fallen brick
directly. Use **8** to cycle to it if you have selected another brick.

| Editor key | Action |
|---|---|
| 6 | Add a brick at the last cursor position |
| Arrow keys | Move the held brick one stud |
| 7 | Rotate by 90° |
| Enter / Space | Press into place / drop freely |
| 8 / 9 | Cycle selection / lift selected brick for editing |
| Delete | Remove the selected brick unless it supports another |
| Backspace or 0 | Clear the workspace and start again with 6 |
| - / = | Save to builds/target.json / load that file |
| 5 | Preview a structural plan and export the unordered target |
| 4 | Open the robot scene with the planner's order |
| . | Open the robot scene with the manual order |

The cursor keeps the last rotation. Save before leaving the editor to keep the design.
See [Phase 2 results and limitations](docs/phase2.md).

## Phase 2 brick contact lab

    .\.venv\Scripts\python.exe main.py --bricks

Wait for the top brick to settle. Tap **6** to press, **7** to lift and
**8** to pull apart. Wait for each motion to finish. **9** cycles through
four placements and **0** resets the current one. The viewer runs in slow
motion. See [brick physics and test results](docs/bricks.md).

## Watch the block transfer

From the repository root in PowerShell, run

    .\.venv\Scripts\python.exe main.py --block

Focus the viewer and press **P**. The arm picks up a loose red box and moves
it across the bench. Watch the terminal for each stage and the measured final
error. Press **R** then **P** to replay. Close the window to quit.

## Drive the arm manually

    .\.venv\Scripts\python.exe main.py

| Key | Action |
|---|---|
| P | Run or pause either mode |
| R | Reset and pause |
| X | Cancel the move and hold measured angles. Reset to restart a trial |
| 1 2 3 4 5 | Add 5° to pan, lift, elbow flex, wrist flex or wrist roll |
| 6 7 8 9 0 | Subtract 5° from pan, lift, elbow flex, wrist flex or wrist roll |
| G | Toggle jaw between 0 and 0.6 rad |
| H | Return all six targets to zero |

Use the top number row. The pairs are 1/6, 2/7, 3/8, 4/9 and 5/0.
Manual movement keys start physics even when paused. Repeated taps add up
in 5° steps. Watch the measured angle and target in the viewer.
Joint keys are disabled in the automatic block demo.
The zero pose is a simulation reference, not a hardware homing procedure.

## Install and test

The project environment is already installed locally. For a fresh checkout use

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Run the headless suite with

    .\.venv\Scripts\python.exe -m pytest -q

[Model audit](docs/model.md) · [Phase 1 walkthrough and results](docs/phase1.md) ·
[MuJoCo Python guide](https://mujoco.readthedocs.io/en/stable/python.html)

## Reproduce the Phase 3 benchmark

From the repository root in the project environment, run

    python -m benchmarks.summary
    python -m benchmarks.run --dataset development --output development-run.jsonl
    python -m benchmarks.run --dataset heldout --workers 5 --output local-run.jsonl

The first command reads the archived results. The last two create new
files and refuse to overwrite an existing run. Each case starts from a
fresh scene. Use one worker for sequential timing. See the
[benchmark report](docs/benchmark.md) for the dataset and scoring.
