# Maths behind the SO-101

Use metres, radians, seconds and newtons in the code. Convert to millimetres and degrees for display. The first worked example uses millimetres throughout.

## 1. Where is the gripper?

A coordinate only has meaning relative to a frame. Imagine a fingertip at (100, 0, 0) mm in the wrist frame. The wrist is rotated 90° about Z and its origin lies at (20, 0, 0) mm in the parent frame. Multiply the point by the rotation matrix, then add the translation.

$$
p_{parent} =
\begin{bmatrix}0&-1&0\\1&0&0\\0&0&1\end{bmatrix}
\begin{bmatrix}100\\0\\0\end{bmatrix}
+\begin{bmatrix}20\\0\\0\end{bmatrix}
=\begin{bmatrix}20\\100\\0\end{bmatrix}
$$

Adding the translation first would give (0, 120, 0). That rotates the offset too. This is why matrix order matters.

[Forward kinematics](../../robotics/kinematics.py) puts rotation and translation into a single 4×4 matrix. A point gets a fourth coordinate of 1 so that multiplication adds the translation. A direction gets 0 because changing the origin leaves a direction unchanged.

$$
T=\begin{bmatrix}R&t\\0&1\end{bmatrix},
\qquad T_{world,tool}=T_{world,base}\,T_{base,shoulder}\cdots T_{wrist,tool}
$$

The rightmost transform acts first. On our arm, the final transform alone can change the reported height by about 98 mm. Try the [two-frame experiment](walkthrough.md).

## 2. How do we work backwards?

Let q be the five arm angles. The position Jacobian describes the effect of a small change in each angle. Its first column answers “How does the tool move if only shoulder pan changes?”

$$
\Delta p \approx J_p(q)\Delta q,\qquad
(J_p)_{ij}=\frac{\partial p_i}{\partial q_j}
$$

Suppose one entry is −0.15 m/rad. Increasing that joint by 0.01 rad changes the corresponding position by about −1.5 mm, locally. For a large move the derivatives change, so we need to recalculate.

`Kinematics.vertical` asks SciPy to minimize a vector containing three position errors and three rotation errors. The latter come from the rotation taking the target frame to the current frame. The solver estimates derivatives numerically and respects the joint bounds. Five adjustable angles cannot independently satisfy six arbitrary requirements.

**Why multiply rotational error by 0.1?** A fingertip 0.1 m from an axis sweeps an arc of 0.1 × 0.002 = 0.0002 m for a 0.002 rad turn. This gives angle error a length scale. After optimization the code checks position and rotation separately, so one good score cannot hide a poor one.

## 3. How long should a 5° move take?

The [controller](../../robotics/controller.py) blends the start and end angles using normalized time u = t/T.

$$
s(u)=10u^3-15u^4+6u^5,\qquad q(t)=q_0+(q_1-q_0)s(u)
$$

Differentiating gives $s'(u)=30u^2(1-u)^2$. At either endpoint velocity and acceleration vanish. The peak slope is 1.875 at halfway. The peak absolute second derivative is about 5.774. If D is the largest requested joint displacement in radians, the two limits give

$$
T \geq \max\left(\frac{1.875D}{v_{max}},\sqrt{\frac{5.774D}{a_{max}}}\right).
$$

For 5° or 0.08727 rad, using 1 rad/s and 4 rad/s² gives about 0.164 s and 0.355 s. Acceleration sets the duration. At 1 ms per step the command takes 355 samples. The arm may still be settling when the last sample arrives.

## 4. How much force does insertion require?

There are two separate experiments.

**Measure the brick pair.** Put the lower brick on a rigid support over a force gauge or load cell. Zero the reading with the fixture and lower brick in place. Use a guided vertical press, record force against insertion depth, and identify when the brick fully seats. Record the peak during insertion separately from the force applied against the hard stop afterwards. Repeat at a consistent speed for different overlaps and brick pairs. Report the spread and keep jammed trials separate. Pulling the bricks apart measures retention.

**Estimate what the arm can supply.** For a single planar joint, the moment magnitude is force times perpendicular distance. A 3.62 N force at an assumed 0.20 m lever arm contributes 0.724 N·m. The [bridge trial](../phase2.md) supplied the force value. The lever arm here is illustrative. Each joint has its own axis and lever arm.

### A calculation using the simulated arm

For a small motion, work at the tool equals work at the joints for an ideal rigid linkage. Substituting the Jacobian expression gives

$$
F^T\Delta p = F^TJ_p\Delta q = (J_p^TF)^T\Delta q.
$$

The external force contributes joint torques $J_p^TF$. For a downward press the surface pushes **up** on the arm. If g is the torque needed to hold the unloaded arm still against gravity, the simplified static motor demand is

$$
\tau_{motor} \approx g-J_p^T F_{reaction}.
$$

In a replay of `single`, the peak monitored contact was 3.577 N. I approximated it as one upward load at the brick-bottom centre, rigidly carried by the gripper. The table uses the pose just after that step. Torque columns are in N·m.

| Joint | Vertical derivative (m/rad) | Gravity hold | Reaction contribution | Estimated motor | Simulated actuator |
|---|---:|---:|---:|---:|---:|
| Shoulder lift | −0.1509 | −0.3845 | −0.5398 | +0.1553 | +0.1441 |
| Elbow flex | −0.1268 | −0.3126 | −0.4537 | +0.1411 | +0.0584 |
| Wrist flex | −0.0021 | −0.0024 | −0.0073 | +0.0050 | −0.1923 |

For shoulder lift, −0.3845 − (−0.5398) = +0.1553. Gravity assists the press here. Blindly adding magnitudes would overestimate demand.

**Why is the wrist estimate so far off?** The calculation collapses multiple contact forces into a single vertical force and omits contact moments, brick weight, motion and friction. The wrist discrepancy shows the approximation is incomplete. It does not tell us which omitted effect dominates. The [walkthrough](walkthrough.md) shows how to reproduce these values.

To estimate a static limit, vary F and require every joint to stay inside its available torque range at that pose. Then repeat along the approach. The [6 V stall rating](../model.md) is a peak value, and actual sustained performance still needs measurement. The simulation's 0.08 N connection trigger and 4 N abort threshold are software settings. Neither answers how hard a real brick is to press.

Further reading · [Modern Robotics, Statics of Open Chains](https://modernrobotics.northwestern.edu/nu-gm-book-resource/5-2-statics-of-open-chains/)

## Phase 3 · From an editor pose to a robot target

A saved grid location travels with the plate. First express the measured
brick in the editor plate's frame, then apply the robot plate's transform.

    local pose = inverse(editor plate pose) × measured brick pose
    robot goal = robot plate pose × local pose

For the [bridge](walkthrough.md#work-through-a-three-brick-bridge), pillar
A is at (0, −2, 0). Its bottom centre is 16 mm along negative Y from the
plate origin. The robot plate's top surface is centred at (210, −60, 9.6)
mm. With parallel plate axes, A belongs at (210, −76, 9.6) mm. Span C at
(0, 0, 1) belongs at (210, −60, 19.2) mm. Rotating a plate also rotates
the offset. The [frame test](../../tests/test_structure.py) exercises that case.

### Why correct for support tilt?

A support tilted by 1° shifts a point 9.6 mm directly above its base by
about 9.6 × sin(1°) = **0.168 mm** sideways. That exceeds the 0.1 mm
threshold used by [support_shift](../../robotics/assembly.py). For offset
bricks the controller rotates the full vector to the mating point and
averages the lateral shifts across supports.

## Phase 3 · Scoring two grips

Two 15.8 mm wide bricks on centres two pitches apart leave
2 × 8 − 15.8 = **0.2 mm** between them. A finger may need more space.
[AccessCheck](../../robotics/access.py) rejects colliding routes first.
For each surviving grip, it measures the smallest sampled jaw clearance
to earlier bricks during insertion, opening and lateral withdrawal.

    added score in mm = min(clearance in mm, 1.0) − grip penalty

Width costs 0 and length costs 0.5. Suppose two routes share the same
earlier steps. Width with 0.3 mm clearance adds 0.3. Length with 1.4 mm
adds 1.0 − 0.5 = 0.5 and wins. If width clearance rises to 0.8 mm,
width wins. The planner adds these scores along each candidate route.

## Phase 3 · How far can a brick fall before detection?

The assembly timestep is 0.5 ms. The grip monitor samples about every 4 ms,
or eight steps. It raises a fault when the last two-finger contact was more
than 16 ms ago. At ideal sampling instants the next check is at 20 ms.
A brick falling from rest under gravity travels

    0.5 × 9.81 m/s² × (0.020 s)² ≈ 0.00196 m

That is about 2 mm, roughly one fifth of a brick body height. Initial
velocity, friction and the time of the last contact all affect the result.
This estimate explains why detecting a drop still requires measuring
where the brick actually lands.

## Phase 3 · Choosing an assignment

Suppose a candidate pairing has 0.3 mm translation error and 0.9° rotation
error. Dividing each by its tolerance gives 0.3 / 0.5 = 0.6 and 0.9 / 1 = 0.9.
Its worst ratio is 0.9. Repeat across all bricks and keep the largest ratio.
The best assignment minimizes that maximum. A score above 1 means at least
one pose missed a limit. Connections and motion are checked separately.

There are 5 × 4 × 3 × 2 × 1 = 120 assignments for five identical bricks.
The cost of every possible pairing can be calculated once in 25 comparisons.

## Phase 4 · Translate pixel error into a length

RGB silhouette fitting compares two sets of pixels for each view. If
`P` is the union of the projected brick envelopes and `F` is the
observed foreground, the error is `|P △ F| / |F|`. This counts both
unexplained foreground and projected brick pixels with no support.
The search compares the two best layouts because a tiny error can
still leave the seam between same-color bricks ambiguous.
[Phase 4 follow-up](../phase4.md#always-on-simulation-and-silhouette-recovery)

At the overhead camera, focal length is about 521 pixels and a plate
point is about 145 mm away. A one-pixel lateral error maps to roughly
145/521 = 0.278 mm at that depth. A 0.25 mm alignment correction therefore
requires better than one pixel before accounting for calibration drift or
occlusion. The oblique view adds a different depth constraint, while
an inaccurate edge measurement can bias both rotation and position.
See [calibration and camera stress](../phase4.md#calibration-and-camera-stress).

In corner-based pose refinement, scale each pixel residual by its
uncertainty. A 1 px residual at 0.5 px standard deviation contributes a
squared normalized error of 4. At 1.0 px it contributes 1. Calibration
uncertainty therefore lowers the influence of that observation. The fit
uses rectification reprojection error and focal uncertainty, with focal
error growing away from the principal point.
[Pose fit](../phase4.md#expanded-scan-pose-and-recovery-checks)

### Compare playback time and physics time

One embedded build batch advances 64 steps × 0.5 ms = 32 ms of
simulation. With a scheduled interval of 16 ms per batch, the nominal
playback rate is 32/16 = 2× real time when the machine keeps up. Rendering
and vision add wall-clock delay when they exceed that budget. In the
single-brick replay, 20.08 s of simulation took 17.81 s from the end of
the supply animation, or about 1.13 simulated seconds per wall second.

The replay used 320 × 240 sidebar previews, each with 76,800 pixels.
The current sidebar uses 400 × 300, or 120,000 pixels, about 39% of the
307,200 pixels in a 640 × 480 perception frame. Scene setup, GPU readback
and UI updates also contribute to render time.
[Playback replay](journal.md#phase-4--playback-slows-when-every-camera-is-rendered)

### Estimate a gap across the mating studs

The outer stud centers along a 2×4 brick are three 8 mm pitches apart. A 1° tilt along that 24 mm span changes the height by approximately `24 × sin(1°) = 0.42 mm`. A center-height check can therefore miss a raised end. The verifier evaluates the observed surfaces at each mating stud and currently withholds acceptance for a gap above 0.45 mm. This is an RGB rehearsal tolerance, with physical accuracy still to be measured. [Gap calculation](../../robotics/visual_verification.py)

### Convert encoder counts into joint angles

The SO-101 adapter uses 4096 counts per turn. Multiply the difference from the measured zero by `2π / 4096` radians per count and by the calibrated direction. For a zero of 2048, a reading of 2080 and direction −1 gives `−32 × 2π / 4096 ≈ −0.0491 rad`, or −2.81°. These counts are an example. Measure the real zero and travel range for each joint. [Joint adapter](../../robotics/so101.py)
