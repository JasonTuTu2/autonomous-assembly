# Interview practice

Try each question aloud before opening the answer. Give a mechanism, a project example and one limitation. Then use the follow-up to see whether you can apply the idea to a new situation.

## Phase 1 · Control and kinematics

<details>
<summary>1. Why can the arm reach its target angle while the controller still reports busy?</summary>

A moving joint can cross the target and overshoot. The controller waits until the command path is exhausted, position error is below 0.003 rad and speed is below 0.02 rad/s. The checks apply to every joint being tracked.

**Follow-up.** Why exempt the jaw during a grasp? A successful grip can prevent the jaw reaching its commanded angle. The transfer routine separately checks contact on both fingers and whether the object rises.

</details>

<details>
<summary>2. What do the proportional and derivative terms do?</summary>

The proportional term produces torque in response to angular error. For a stationary target, the derivative term opposes motion. Picture a joint approaching its destination quickly. The error is small, but the derivative term can still brake it.

**Follow-up.** Would doubling the proportional gain double the available torque? Only while the requested force stays within the actuator limits. A saturated motor cannot produce another twofold increase.

</details>

<details>
<summary>3. How could the forward-kinematics test pass with a wrong link length?</summary>

Both calculations read the same model geometry. Matching MuJoCo across 50 sampled configurations is evidence that the transform implementation is consistent. A shared dimensional error could survive every comparison.

**Follow-up.** How would you test independently? Measure several physical poses from a calibrated base frame to the same marked point on the gripper. Check the site offset before attributing a discrepancy to link length.

</details>

<details>
<summary>4. Why can a point be reachable while a grasp at that point fails?</summary>

The fingers need an orientation, clearance, an approach and a way back out. The SO-101 has five arm joints. Its sixth actuator changes jaw opening. A point reached with the tool sideways might be unreachable with the fingers down.

**Follow-up.** If numerical IK fails, what can you conclude? The selected seeds and limits yielded no acceptable solution. Try another starting posture or grasp and examine the residual errors before declaring physical impossibility.

</details>

<details>
<summary>5. What is a singularity, and how could you notice one during a straight descent?</summary>

Near a singularity the arm has very little instantaneous mobility in some direction. A small requested tool displacement can demand a large joint change. Watch for adjacent Cartesian waypoints that require sharply different angles.

**Follow-up.** Would slowing down help? It can reduce joint rates for a feasible path. It cannot restore a missing direction of motion at an exact singularity. A different approach may be needed.

</details>

## Phase 2 · Contact and assembly

<details>
<summary>6. How could two bricks look stacked yet separate when lifted?</summary>

Gravity can seat a brick without engaging a connection. The model checks compatible alignment, insertion depth and a sustained normal load. The default 8 ms press requirement takes 16 consecutive physics steps at 0.5 ms each.

**Follow-up.** Why track time? A fixed step count would silently change the required press duration when we adjust the timestep.

</details>

<details>
<summary>7. Why can a bridge touch two supports but use one new weld?</summary>

Both supports already connect to the baseplate. A second new weld would close a constraint loop. The model avoids that redundant constraint while retaining contact forces on both sides.

**Follow-up.** Can we infer load sharing from the weld count? No. Check contact forces and support geometry. One active weld can coexist with several load-bearing surfaces.

</details>

<details>
<summary>8. A brick stops about 1.6 mm above its target and force rises. What do you check first?</summary>

That gap is close to the stud height. Inspect contact pairs and measure lateral offset and tilt relative to the actual supports. The brick may be sitting on a stud instead of entering the cavity. The height is a clue, not proof.

**Follow-up.** Why inspect previous layers? Errors accumulate. A perfectly commanded grid location can miss a supporting brick that shifted after release.

</details>

<details>
<summary>9. Did the 3.62 N bridge result prove the physical SO-101 is strong enough?</summary>

No. It was a peak simulated contact reading. Real insertion resistance needs a measured force-versus-depth curve. Available pressing force depends on posture, gravity, motor limits and how the gripper transmits the load.

**Follow-up.** Why use the Jacobian transpose? It maps an external load at a specified point into torque contributions for each joint. The [worked example](math.md) shows why a single assumed lever arm can mislead.

</details>

<details>
<summary>10. How would you tell whether a failure belongs to planning or execution?</summary>

Replay the same supplied order from the same initial state and log the first divergence. An approach that requires passing through a placed brick indicates a feasibility problem. A physically clear move that drops the object calls for inspection of grip and motion.

**Follow-up.** What would make the autonomous benchmark fair? Withhold the construction order, use previously unseen targets, define feasibility independently and record planning failures separately from execution failures.

</details>

## Phase 3 · Autonomous planning

<details>
<summary>11. Why can an unwelded Space drop become a target?</summary>

The editor needs a reproducible design. A settled, supported brick can
supply its plate-relative position and yaw. The isolated stability trial
and the robot then have to establish real simulated connections.

**Follow-up.** What prevents a fallen brick from becoming a target? The
editor checks the measured pose against the plate bounds, grid, layer
and orientation rules. The original cursor can be far from the brick.

</details>

<details>
<summary>12. How does a three-brick bridge reduce six possible orders to two?</summary>

Both pillars must precede the span. Either pillar can go first. The
[worked bridge](walkthrough.md#work-through-a-three-brick-bridge) shows
how each contributes four studs.

**Follow-up.** What if one pillar blocks the approach to the other? Check
the alternative grip and wrist pose. If neither works, depth-first search
can backtrack and try the opposite order.

</details>

<details>
<summary>13. Why can a longer grip help even if the target yaw stays the same?</summary>

The jaws occupy different space around the brick. Side-by-side 2×4 bricks
leave only 0.2 mm between their long faces. Gripping the ends leaves that
gap clear.

**Follow-up.** Why keep the width grip? It slipped less during transport.
The [scoring example](math.md#phase-3--scoring-two-grips) shows how
clearance can outweigh the preference for width.

</details>

## Phase 3 · Recovery

**Why wait briefly before declaring a drop?** A contact can disappear for
a solver step. Requiring a sustained gap reduces false alarms at the cost
of [detection delay](math.md).

**When is a second press a bad idea?** A missing connection can mean a
tipped brick, a jam or a shifted support. Check pose, motion and load before
regripping. An overload ends the current attempt.

**How do you know the retry actually worked?** Inspect the event sequence,
the continuously advancing clock, and the final measured poses and active
connections. A retry counter alone only proves that a handler ran.

## Phase 3 · Evaluating a replica

**Why can a bridge pass with a different set of welds?** The support
geometry determines valid neighbours. Multiple spanning trees can connect
those neighbours to the plate without redundant solver constraints.

**Why report a first run and a replay separately?** After inspecting errors
from a target, that target is familiar. A replay measures whether a change
helped on the same examples. New unseen targets give a separate estimate
of generalization.

**Why can a robot plan succeed and the replica fail?** The planner samples
a predicted trajectory. Grip slip, support tilt and contact forces change
during execution. Verification measures what remained after release.

**Does the 90% replay establish 90% success on unseen layouts?** The
first exposure achieved 70%. The same layouts were then used to assess
changes. A fresh held-out set would test whether the improvement carries
over, especially on multi-brick builds.

## Practise a one-minute project summary

Try covering the following points without reading the answers.

- **Goal.** Explain what the user builds and what the robot receives today.
- **Engineering challenge.** Pick one failure from the [journal](journal.md) and describe the observation that changed the design.
- **Evidence.** Quote one result with units and explain the test conditions.
- **Boundary.** Explain what a physical experiment or an unseen target would test next.

If you can explain why the same bridge teaches us about control, constraints and the limits of simulation, you have a stronger answer than a list of libraries.

## Phase 4 · Camera evidence and insertion

<details>
<summary>Why can a two-view silhouette recover a stack and still withhold a touching pair?</summary>

Distinct layers change how the brick union projects into the oblique
view. Two arrangements of identically colored touching bricks can
produce almost the same outer silhouette. A small projection error
therefore needs a second check for the margin between the best layouts.
[Phase 4 follow-up](../phase4.md#always-on-simulation-and-silhouette-recovery)
</details>

**Why can mask AP improve without a successful replica?** AP scores
individual masks. Assembly requires an unambiguous paired layout,
accurate position during motion, feasible insertion, and a verified
replica. Errors at any of those stages can stop the whole sequence.

**What should happen when one camera loses the brick?** Check capture
freshness, try a bounded recapture, and move an empty arm out of the
view only along a screened route. Persistent uncertainty should prevent
further placement. See the [camera guard](../phase4.md#45--camera-driven-assembly).

**What happens when the third camera helps layout recovery but the robot
still jams?** Report scan acceptance and verified assembly separately.
Explain which inputs the scanner, planner, controller, and independent
verifier use. [Matched experiment](../phase4.md#expanded-scan-pose-and-recovery-checks)

**How can the camera panels update faster without changing how the arm
seats a brick?** Draw smaller previews from the display scene. Keep the
controller's calibrated images and timestamps tied to physics time.
Compare wall time and simulated time on the same replay, then check that
the alignment observations and build result agree.
[Playback calculation](math.md#compare-playback-time-and-physics-time)

**Why leave a five-brick replica in place if the top brick missed its
angle tolerance?** Final verification can fail on pose even when every
brick is connected. Screen a new grip and pull in a copy of the workcell.
If the grip fails or a support shifts in rehearsal, stop with the
assembled prefix intact.
[Repair replay](../phase4.md#recover-from-a-failed-camera-guided-placement)

**Which decision comes from YOLO, and which comes from path planning?** YOLO proposes per-image brick masks. Geometry turns them into a target, the assembly planner chooses support order and grips, and routing screens the motion between wrist poses. Inverse kinematics and joint control execute the route. [Full walkthrough](walkthrough.md#phase-4--follow-rgb-into-a-robot-move)

**What does a four-camera verification pass establish?** Fresh RGB evidence supports the observed pose, mating gap and stability after release. Stud retention still needs physical measurement. MuJoCo provides an independent force ceiling during rehearsal. [Gap calculation](math.md#estimate-a-gap-across-the-mating-studs)

**What can the bench tools prove before an arm is present?** A fake bus tests command and encoder mapping. Saved RGB checkpoints exercise the simulated pickup, alignment and verification again. Hardware tests are still needed for physical readback, camera latency and motion under load. [Bench setup](../hardware.md)
