# SO-101 follower model audit

## Provenance

[TheRobotStudio SO-ARM100, Simulation/SO101](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101)
provides the new-calibration follower MJCF and 13 referenced STL meshes.
The original XML, meshes and upstream Apache 2.0 LICENSE are in assets/robots/so101.
The [print files](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/STL/SO101)
are separate manufacturing resources. No camera or leader components were added.

## Geometry and calibration

The fixed base origin is on the 1.2 × 0.9 m tabletop at world z = 0. Gravity points down.
At zero the gripperframe site is approximately (391.36, −0.01, 226.47) mm in world coordinates.
This reference site still needs comparison with a physical grasp centre. Each hinge rotates
about its own local +Z. The parent transforms orient those axes differently in world space.

| Joint | Parent offset (mm, rounded) | Travel (rad) | Child mass (g) |
|---|---|---|---:|
| shoulder_pan | 38.84, 0, 62.4 | −1.920 … 1.920 | 100.006 |
| shoulder_lift | −30.40, −18.28, −54.2 | −1.745 … 1.745 | 103 |
| elbow_flex | −112.57, −28, 0 | −1.690 … 1.690 | 104 |
| wrist_flex | −134.9, 5.2, 0 | −1.658 … 1.658 | 79 |
| wrist_roll | 0, −61.1, 18.1 | −2.744 … 2.841 | 87 |
| gripper | 20.2, 18.8, −23.4 | −0.175 … 1.745 | 12 |

Compared the six hinge origins, rotations, axes and ranges with so101_new_calib.urdf.
Translations and axes matched. Rotation discrepancies were below 0.000006 rad and
range discrepancies below 0.00001 rad. Both descriptions share CAD ancestry.
The 147 g base brings model mass to 632.006 g. All principal inertias are positive.
Masses, inertia tensors, actual stops and link dimensions await physical measurement.

## Local changes and assumptions

- workbench.xml includes the original XML, sets implicitfast at 1 ms and adds lighting,
  table and a deliberately partial 86 × 70 × 14 mm pedestal collision box. Upstream omitted
  base collisions. A taller box intersected the rotating shoulder. The current box misses
  some base surfaces. Moving links retain upstream mesh collisions. Convex contact geometry
  may distort contact around the jaw. Group 3 is hidden only for display.
- The [follower parts list](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96)
  specifies six 1:345 STS3215 servos. Assume the 7.4 V variant operated at the
  [FEETECH datasheet](https://mantech.co.za/Datasheets/Products/STS3215-200620A.pdf)
  6 V test point. The actual kit supply may differ. At 6 V, peak stall torque is
  16.5 kgf cm × 0.0980665 ≈ 1.62 N m and no-load speed is 60° / 0.238 s ≈ 4.40 rad/s.
  The MJCF allows 3.35 N m. The URDF lists 10 N m and 10 rad/s. Neither describes this operating point.
- Python aligns target ranges with hinge limits and approximates a linear decrease in
  available driving torque to zero at free speed. Reverse braking retains the peak cap.
  External forces can still accelerate a joint. This does not model heating, shared supply,
  continuous torque, backlash or calibrated servo response. The upstream gains, damping,
  friction and reflected inertia remain estimates. MuJoCo joint stops are compliant.
  Opening the raw XML alone bypasses Python motor limits.

## Progress

1.1–1.2 tested on Windows. Nine headless tests cover geometry, limits, gravity hold,
pause/reset, six individual actuator responses and speed-dependent torque. Native viewer
smoke test exercised P, G and R through callbacks. Jaw reached 0.599997 rad after 1.008 s.
These are unloaded checks. Full travel, grasp strength and hardware accuracy remain unverified.

Next is 1.3, joint commands with smooth targets, completion checks and collision reporting.
No LEGO manipulation or autonomous planning yet.
