# Phase 2 · Building from a supplied order

The [README](../README.md) has commands and controls. See also the
[brick geometry, connection rules and attribution](bricks.md).

## 2.3 · Manual workspace

The fixed 8×8 plate matches the robot workspace. Row coordinates start at the plate centre and measure
brick centres in stud pitches. A 0° brick runs along X. The editor highlights
the selection in orange. The held brick is translucent. Five free bodies are
preallocated because the viewer uses a compiled model. Unused bodies are
parked out of view. Only the held brick and unused slots receive direct state
updates during editing. Once dropped, a brick is subject to physics.

Enter drops the brick from 7 mm above the highest layer, allows 75 ms to settle,
applies 0.18 N for 50 ms, then allows 60 ms to settle. Space omits the press.
A free drop can be saved once settled, upright, on-grid and supported.
Delete checks live vertical contacts and active bonds, so a fallen brick
can be removed even when its original drop position is occupied.
Backspace and 0 clear only the live scene, including the selection and bonds.

Saves contain [x, y, degrees, layer] records in placement order. The editor
checks measured position, attitude, speed and geometric support. Loading first
replays the order in a separate model. A failed replay preserves the live
build. Saving replaces the previous local target file. The robot receives
the supplied order directly when you press the period key. This leaves the
editor, so save first if you want to return to the build later.

## 2.4–2.5 · Grasp and insertion

The original follower jaws approach a loose upright brick across its narrow
dimension. At pickup the gripper body origin is 106.5 mm above the bench and
shifted 3.5 mm towards the fixed finger. Grip torque is capped at 0.14 N m.
The arm checks two-sided contact, lifts, travels with the wrist at 158 mm and
rotates by a quarter turn if needed. Gravity, contact and friction carry the
brick. No constraint attaches the gripper to it.

A development run showed over 1 mm of horizontal error after transport. The
correction uses exact simulated brick position, including slip, to adjust the
last approach. Measured drift of supporting bricks shifts the next target.
This helped resolve a jam on the third layer. A real arm would need a way to
estimate those errors. The final descent is commanded at up to 10 mm/s with
0.4 mm extra travel for compliant seating. The software stops on excessive
slip, alignment error, loss of contact at checkpoints or excessive load.

Peak load here means the sum of near-vertical normal contact forces between
the held brick and its supports during seating and release. An early 1.5 N
cutoff stopped the simulated insertion. The selected 4 N abort threshold is
a development setting. It is distinct from the 0.08 N threshold used to
activate a connection and from the servo torque limits. The monitor detects
an excursion after the physics step. It is not a calibrated force controller.
Neither threshold estimates the insertion force of physical bricks.

## 2.6 · Collision checks

Controller paths sample arm and table geometry in isolated data. Live contact
checks run at 0.5 ms intervals. The active brick may touch the two fingers,
but other bricks may not touch the robot. During transport and alignment the
held brick must clear the bench, plate and other bricks. The jaw opens to
0.09 rad on release and moves 1 mm laterally before retraction. A wider jaw
opening struck a neighbouring stud during development.

These checks cannot guarantee a collision-free path. Dynamic obstacles and
the plate are checked during execution. The arm can disturb the scene before
it stops. An unsupported order may stop without a retry. Reset before trying
another order. The shoulder and jaw collision shapes inherit the approximations
in the [robot model audit](model.md).

## 2.7–2.8 · Regression results

The robot scene has three supply positions and a fixed 8×8 destination plate.
The cases below share one controller. Each step checks attachment to the plate
through the connection graph and rechecks all placed bricks after retraction.
The Phase 2 thresholds are 0.5 mm 3D position error and 1.5° orientation error.
Results report the largest final error across the bricks in each scene.

| Supplied order | Bricks | Position (mm) | Orientation (°) | Peak contact (N) |
|---|---:|---:|---:|---:|
| single | 1 | 0.117 | 0.569 | 3.58 |
| rotated | 1 | 0.129 | 0.606 | 3.09 |
| stack | 2 | 0.181 | 1.152 | 3.58 |
| step | 2 | 0.138 | 0.877 | 3.58 |
| tower | 3 | 0.471 | 1.145 | 3.58 |
| bridge | 3 | 0.120 | 0.293 | 3.62 |

The bridge spans two supports. The spanning-forest rule omits a redundant
weld when both supports already connect to the plate. Physical contact still
acts on both sides. A connection graph alone does not prove equal load sharing.
The stack and tower exceed the proposed Phase 3 target of 1°. These deterministic
development examples do not measure success on unseen structures.

Run the suite with `.\.venv\Scripts\python.exe -m pytest -q`. It includes
weak closing torque, finger displacement of a loose brick, an unpressed
overhang tipping, failed alignment, release under tension, editor replay and
the six physical builds. The Windows viewer also exercised a one-brick handoff
from the editor, pause, resume and final verification.

Future work includes physical calibration, more robust orientation correction,
expanded supply capacity, autonomous ordering and recovery. Phase 3 has not
started.
