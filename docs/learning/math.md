# Maths behind the arm

## Phase 1 · How does a joint angle move a point?

In [forward kinematics](../../robotics/kinematics.py), a link rotates a point
in its local frame and translates it into the parent frame.

$$p_{parent}=R p_{local}+t$$

Take a point 100 mm along local X. A 90° turn about Z sends it to
(0, 100, 0) mm. Add a translation of (20, 0, 0) mm and the result is
(20, 100, 0) mm. Reversing the order gives (0, 120, 0) mm.
The arm repeats this calculation along its chain using 4×4 transforms.

**Why does the inverse solver multiply angle error by 0.1?** A fingertip
at radius r travels an arc of length rθ. At 0.1 m, an error of 0.002 rad
corresponds to about 0.2 mm of travel. That gives the solver a length
scale for comparing rotation with position error.

## Phase 2 · Can the arm press a brick?

For one joint, the moment of a force equals force times the perpendicular
distance from the axis to the force's line of action, for a planar load.

$$|\tau|=F d_{\perp}$$

The [bridge trial](../phase2.md) peaked at 3.62 N. **Suppose** the vertical
load acts 0.20 m horizontally from a horizontal joint axis in the motion
plane. Its contribution is 3.62 × 0.20 = **0.724 N·m**.

That example leaves out gravity, acceleration and the other joints.
Changing the pose changes each lever arm. Comparing 0.724 N·m with one
servo's stall rating cannot establish whether the real arm can insert a brick.
