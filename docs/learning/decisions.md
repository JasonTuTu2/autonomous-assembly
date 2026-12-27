# Engineering decisions

Each entry explains a choice, the cost we accepted and what evidence would justify changing it. For the exact parameters, see the [model audit](../model.md) and [brick notes](../bricks.md).

## Phase 1 · Making the arm believable

### 1. Preserve the follower model and apply motor limits in Python

The official geometry gives us the link frames, joint axes and original fingers we intend to build. That makes it a useful starting point. Its actuator settings are a separate question. The XML permits 3.35 N·m, while the chosen 6 V servo reference gives about 1.62 N·m at stall.

[Simulation.step](../../simulation/environment.py) reduces available driving torque as speed rises. This lets the arm lag or stall when asked for too much. The original files stay easy to compare against upstream revisions.

**Cost.** Opening the XML directly skips these limits. The speed curve is approximate, and the model omits heating and supply voltage sag. When hardware is available, compare loaded motion at several speeds and poses before tuning gains.

### 2. Ask for a task the five joints can perform

The sixth motor closes the jaw. The other five must handle the wrist's position and orientation. A general tool pose has three position and three rotation components. Arbitrary combinations can exceed what this arm can reach.

We start with vertical approaches and selected yaw angles. [The solver](../../robotics/kinematics.py) still checks all components of the requested pose. It tries several initial guesses and rejects excessive residual error. Relaxing every orientation constraint might reach more positions but could leave a fingertip pointed into the plate.

**When to revisit.** If otherwise useful placements fail, test another grasp direction or supply location. Preserve the original acceptance checks so the comparison is meaningful.

### 3. Check motion twice

Before moving, [check_path](../../robotics/motion.py) samples the arm and workbench in separate simulation data. During execution the controller monitors actual contacts. A path can pass the first check and still strike a brick that was absent from the planning scene.

A rule that stops on every collision would also block grasping. The assembly controller therefore distinguishes intentional finger contact from a collision with a neighbouring brick. Its permissions change as the brick leaves the table and enters free travel.

**Cost.** Live detection happens after contact begins. If nearby structures frequently move, add them and the carried brick to predictive path checks. Increasing the sampling frequency alone cannot reveal geometry missing from the planning scene.

## Phase 2 · Making a placement testable

### 4. Give the brick two geometric descriptions

A single solid collision box would fill the hollow underside. A detailed mesh can also lose cavities when represented by a convex hull. [The brick generator](../../simulation/brick.py) builds separate walls, studs and hollow tubes. Visual component volumes determine the approximate mass distribution. Collision pieces have zero added mass.

This separation lets us change insertion clearance without changing inertia. It also creates a risk. A visually convincing fit may depend on the extra numerical clearance. Test aligned and deliberately misaligned pairs whenever those dimensions change.

### 5. Preserve the measured fit when the joint engages

We approximate retention with a breakable weld. It activates only after compatible geometry, sufficient depth and sustained contact pressure. The weld stores the relative transform observed at engagement. A brick seated 0.12 mm off centre should retain that small error. Moving it to the exact grid centre would hide the error from the next layer.

[Connections.connected](../../simulation/connections.py) prevents redundant weld loops. In the robot bridge, both lower bricks already connect through the plate. Adding a second weld across the bridge could impose competing rigid constraints. Both support surfaces can still transmit contact forces.

**Cost.** The set of active welds omits some physical interfaces. Use geometric overlap and contact measurements as well when investigating load sharing or deciding which bricks support a new layer.

### 6. Measure the carried brick before committing to descent

Transport introduced over 1 mm of horizontal error in a development run. The measured wrist position alone could not explain where the brick ended up between the fingers. [Assembly.run](../../robotics/assembly.py) measures the brick and supporting layers, corrects the approach, then checks alignment again.

This works because MuJoCo supplies exact poses. Physical hardware will need a sensing or alignment strategy. A useful future experiment is to add known measurement noise and plot placement success against its magnitude.

### 7. Use supplied orders while validating manipulation

A failed tower could come from a poor sequence, a dropped brick or a collision during release. Fixing the sequence lets us reproduce the same manipulation failure. All [six demonstrations](../phase2.md) share one execution routine.

We retained those cases as controller regressions. The [autonomous benchmark](../benchmark.md) withholds the builder's order.

## Phase 3 · Separate the design from the build

A Space drop can settle into a valid design without engaging a weld.
[Extraction](../../simulation/target.py) waits for 40 ms of low motion
within a 0.5 s window, measures poses relative to the plate and checks
grid alignment, overlap and support. The editor and robot share an 8×8
plate. Designs outside that area now fail early. The isolated stability
trial and the completed robot build still require physical connections.

### Why search one placement at a time?

The [planner](../../planning/sequence.py) requires every overlapping
support in the layer below to be present. That conservative rule may
exclude a workable order, but it prunes unsupported branches before
expensive simulation. Depth-first search can backtrack after a failed
path or stability check. It returns the first complete feasible order.
Exploring every successful order could reduce travel at extra planning cost.

## Phase 3 · Limit retries across failure types

A missed grip can turn into a drop and then a failed connection. Giving each
handler its own counter could allow a long chain on a single brick. The
[recovery supervisor](../../robotics/recovery.py) shares two retries per
brick and four across the build. A 60-second simulated placement
deadline includes time spent recovering. These are development settings for short simulated builds.

A second press is only attempted when a released brick is still close to
its target and level. A jam that exceeds the force limit latches a stop.
The same symptom of a missing connection can therefore lead to different
actions depending on the measured load and pose.

### When can the arm keep going?

With an empty gripper, a cleared obstruction can permit a checked retreat.
A fixed post may allow a detour before contact. Sustained unexpected contact or a
press above 4 N stops execution. During a collapse survey the controller
waits 600 ms, verifies surviving placements and rebuilds accessible loose
pieces in dependency order. A detached final brick still seated on its
studs can instead be pressed again. Tipped bricks, attached clumps and
buried supports remain outside the automatic repair cases.

## Phase 3 · Match the target independently

The [verifier](../../robotics/verification.py) considers every assignment
of identical bricks. A half turn preserves a 2×4 brick's geometry. A
quarter turn changes its occupied studs. At five bricks, checking 120
assignments keeps the implementation small enough to audit.

Welding every touching pair can create redundant constraints around a
bridge. Check each active weld against the target support graph, including
stud count, and require a path to the plate for every brick. This permits
different valid spanning trees for the same structure.

## Phase 3 · Grasp choice and target yaw

The target yaw describes where the brick should finish. The grip describes
which two faces the fingers hold. Keeping them separate lets the planner
try another grasp without changing the design. Each candidate must pass its own sampled path.
The planner retains a route for each feasible ending grip. If the best
previous wrist pose blocks the next approach, it can try the other one.
Width gets a 0.5 mm scoring advantage because it proved less sensitive
to slip. The [worked example](math.md#phase-3--scoring-two-grips) shows
when length still wins.
See the [selection rule](../phase3.md#choosing-the-grasp-for-each-placement).

## Phase 4 · Gate motion on camera agreement

Keep the continuous feed separate from inference requests. A camera
producer timestamps frames as it captures them. The consumer checks
frame age and the difference between camera timestamps before pairing
views. A late image from a still connected camera can be as misleading
as an absent image during arm motion.
[Phase 4 follow-up](../phase4.md#always-on-simulation-and-silhouette-recovery)

A stronger detector raised mask AP50 from 0.659 to 0.797. Exact paired
layouts rose from 1/40 to 6/40. The planner needs a coherent layout,
so the camera stage rejects conflicting views and ambiguous assignments.
The physical loop also retains its independent force and contact limits.
See the [Phase 4 replay](../phase4.md#45--camera-driven-assembly) for the
cases that still stop before verification.

Use opposite oblique views by default in the live scan. Compare camera rigs
on identical images and count a withheld target separately from a wrong
acceptance. The [matched replay](../phase4.md#expanded-scan-pose-and-recovery-checks)
shows the coverage and processing-time trade-off.

### Give the previews and the controller different capture schedules

The editor freezes a full-resolution scan when the operator presses **V**.
During RGB assembly, the controller samples the held-brick tracking views
and captures the other views at the checkpoints that need them. The
sidebar renders three smaller previews from the display scene on its own
schedule. This keeps camera selection and the supply animation independent
of the evidence used to move the arm. A pause in the interface can still
occur during synchronous vision work.
[Workcell code path](walkthrough.md#phase-4--follow-rgb-into-a-robot-move)

### Screen a repair before disturbing the replica

A fresh RGB survey must confirm the remaining supports before the
controller relies on them again. A top-brick repair also rehearses the
grip and initial pull in a simulator copy. A candidate that moves a
support or loses the grip is rejected before the live workcell moves.
This can leave the operator with a connected replica that
missed its final pose tolerance, and preserves the assembly for inspection.
[Recovery rules and replay](../phase4.md#recover-from-a-failed-camera-guided-placement)

### Preserve progress when automatic recovery runs out

Keep the paused workcell and record the verified prefix, unfinished
placements, and failed check. A newer RGB observation can justify
resuming a visually uncertain placement. A timeout or exhausted retry
budget needs a changed stock pose, a screened new route, or progress
from staging or verifying a brick before motion continues.
[Recovery controls](../phase4.md#resume-a-paused-camera-guided-build)

### Use the same four views for the hardware rehearsal

Share the three fixed editor views with the build so they also cover the tray. Use one diagonal wrist camera for the mating gap. Cross-check its lateral estimate with fixed-camera evidence when the estimates agree. This trades redundant views for a rig that fits the intended hardware. Pickup now combines RGB stock and lift checks with measured jaw position. Seating uses bounded travel, and two fresh post-release observations gate the next placement. The force-guided simulator path remains available for comparison, and MuJoCo still enforces its independent 4 N ceiling. [Current rehearsal](../phase4.md#four-camera-vision-only-rehearsal)
