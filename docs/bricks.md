# Phase 2.1–2.2 · Brick contact lab

The standalone lab isolates contact mechanics before introducing the arm.
Run `.\.venv\Scripts\python.exe main.py --bricks` and click inside the viewer.
Playback is about one eighth speed at 60 frames per second.

| Key | Experiment |
|---|---|
| 6 | Apply 0.18 N downward to the upper brick for 60 ms. |
| 7 | Lift using a short upward force on the top brick. Compare before and after joining. |
| 8 | Pull joined bricks apart with opposing vertical forces for 6 ms. |
| 9 | Reset to the next placement. |
| 0 | Reset the current placement. |

Allow the stack to settle between pulses. Gravity can seat an aligned brick.
A seated brick still needs a sustained press to lock. In the offset case the
lift acts through the stack's shared centreline to avoid rolling it over.
After release the upper brick can fall back onto the lower one. Watch the
connection indicator to distinguish resting from interlocked.

## Geometry and sources

Adapted from James Jessiman's [LDraw 3001](https://library.ldraw.org/parts/3436),
[3001s01](https://library.ldraw.org/library/official/parts/s/3001s01.dat),
[stud](https://library.ldraw.org/library/official/p/stud.dat) and
[stud4](https://library.ldraw.org/library/official/p/stud4.dat), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code regenerates
the layout from primitives in metres, changes the outer dimensions for clearance,
uses a Z-up frame, approximates the rings with segments and omits branding.
This is an adaptation of a community part description.

The local origin is the centre of the open bottom, with X along the long side.
Body size is 31.8 × 15.8 × 9.6 mm. Eight 4.8 mm studs rise 1.6 mm on an 8 mm grid.
See the [dimension drawing](https://www.robweir.com/blog/publications/The-World-of-ODF.pdf#page=84).
Three hollow tubes have visual outer radius 3.2 mm. Mass is
[2.32 g from BrickLink](https://www.bricklink.com/v2/catalog/catalogitem.page?P=3001&ccName=300101).
Volume-weighted visual primitives supply mass and inertia, counting small
overlaps at ring seams. Estimated centre of mass is 6.14 mm above the opening.

The massless collision shapes preserve the hollow underside. Each stud radius
is reduced to 2.35 mm, walls to 1.3 mm and tube outer radius to 3.05 mm.
Tube collision rims stop 0.08 mm above the support plane. Doing this reduced
resting contacts for the aligned pair from 320 to 32 at a 0.5 ms timestep.
These numerical clearances allow rigid insertion without modelling plastic
deformation. Coefficient of sliding friction 0.45 is an assumption.

## Connection rule

After each step, compare the mating faces in the lower brick's local frame.
Require compatible centres within 0.25 mm, tilt and quarter-turn errors under
1° and vertical spacing within 0.10 mm of a layer. Sum measured normal forces
on near-horizontal contacts between these two bodies. At 0.08 N or more for
8 ms, activate a [MuJoCo weld](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-weld)
at the measured relative transform. No pose correction or world anchor is used.
Each bench owns its model because changing a weld reference modifies model data.

A tensile load over 0.035 N or estimated moment over 0.0005 N m per engaged
stud for 3 ms releases the weld. Moment is estimated from rotational constraint
multipliers near zero rotation error. All force thresholds are provisional.
The lab approximates retention after seating. It does not reproduce a measured
insertion force curve, frictional clutch, shear failure or wear.

One constraint per pair is allowed. Adding a weld that would close a loop is
skipped, so load sharing in redundant assemblies remains approximate.

## Validation

| Placement | Studs joined after press |
|---|---:|
| Aligned | 8 |
| Misaligned by 3 mm | 0 |
| Crossed at 90° | 4 |
| Shifted by one pitch | 6 |

Tests also cover free fall, sliding, incomplete presses, preserved small offsets,
separation under tension, reset and a bridge joined to two supports. Aligned
lift and separation passed at 0.25, 0.5 and 1 ms. The Windows viewer exercised
press, lift, pull and switching placements. Run the suite with
`.\.venv\Scripts\python.exe -m pytest -q`.

Next is 2.3, a manual construction workspace. The four reset cases are bench
experiments. Robotic brick grasping and insertion remain untested.
