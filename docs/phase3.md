# Phase 3 · Planning and monitored execution

## Try the difference

Start the [editor](../README.md). Press 6 then 7 to hold a brick along Y.
Move up twice and press Enter. Add another with 6, move down four times
and press Enter. Add the third, move up twice and press Enter. The result
is a bridge with supports at y = +2 and −2 and a horizontal span in the
next layer.

Press **5**. The terminal should list the negative-Y support first even
though you placed it second. Each pillar shares four studs with the span.
Both pillars must come before the span. **4** opens the robot scene in the
generated order. **P** runs or pauses it. **.** still uses the manual order.

## 3.1–3.3 · Extract and transform

[Extraction](../simulation/target.py) uses the editor to identify active bodies.
It waits for 40 ms of low linear and angular speed, with a 0.5 s timeout.
It reads measured poses and active connections from MuJoCo. Free drops can
define a target if they settle upright on the grid with support. Held,
fallen or unsupported bricks are rejected. The snapshot keeps actual welds
separate from the geometric support graph. Isolated stability trials and
robot execution still require physical connections.

The origin is the centre of the plate's upper surface at the base of the
studs. Each brick origin is the centre of its open bottom. In homogeneous
coordinates the plate-relative pose is inverse(plate) × brick. Multiplying
by the destination plate transform maps it back to world coordinates.
[Frame tests](../tests/test_structure.py) include independently rotated
plates. The live robot bench still uses its original axis-aligned plate.

[Grid records](../planning/structure.py) store x and y in 8 mm pitches,
layer in 9.6 mm increments, and yaw in degrees modulo 180. Residuals above
0.4 mm or 1° are rejected before planning. The format accepts one to five
upright 2×4 bricks with no same-layer overlap. Canonical sorting removes
the user's order. Export replaces builds/phase3.json. The original
builds/target.json remains a separate Phase 2 replay file.

## 3.4–3.6 · Find and check an order

[The dependency graph](../planning/sequence.py) records every shared stud
between adjacent layers. An edge always points up one layer, so cycles
are impossible for this representation. Every upper brick must have at
least one lower neighbour. Requiring all such neighbours first can exclude
some physically possible alternatives.

Depth-first search tries ready bricks in layer, x, y and yaw order.
For each proposed step an [isolated editor](../simulation/planning.py)
releases and presses the next brick, waits for settling and measures the
whole partial structure. If a brick disconnects or the geometry changes,
search tries another branch. Changing branches resets the trial and replays
the retained prefix. The live target is never used for trial placements.

These checks test short-term stability under simulated gravity and a
controlled press. They cannot detect every failure caused by a real arm.
The preview reports structural planning time separately from execution.

## Why measured support poses matter

The [crossed-stack regression](../tests/test_planned_build.py) reproduces
a third-layer jam. Slowing the descent still exceeded 4 N. A tilted
support shifts the top studs relative to the bottom centre. The controller
now uses the measured rotation to estimate lateral shift at the mating
surface when it exceeds the 0.1 mm IK tolerance. The corrected three-brick
test reached 0.481 mm maximum position error, 1.34° orientation error and
3.58 N peak contact. It passed the current 1.5° execution check while
missing the proposed 1° Phase 3 goal. These are simulation measurements.

All six Phase 2 demonstrations still passed after the compensation change.
The original tower now measured 0.483 mm and 1.23°, slightly higher than
its [Phase 2 baseline](phase2.md). The correction does not improve every pose.

## 3.7–3.9 · Check the path and execute

**5** and `--plan` use the structural checks. **4** and `--check` add
[arm access checks](../robotics/access.py) to each candidate prefix.
Search can backtrack and try another construction order. If all fail,
the terminal reports the number of checks and the last rejection.

A separate MuJoCo scene contains the remaining supply and nominal placed
bricks. The screen samples joint motion at most 0.04 rad apart and solves
vertical wrist poses at intervals up to 10 mm along straight segments.
It checks pickup, lift, transfer, wrist rotation, alignment, insertion,
opening and withdrawal. Estimated slip changes the seated grasp offset
from 3.5 to 2 mm and the vertical separation from 106.5 to 108 mm.
A narrow obstacle between samples or unexpected slip can defeat this
prediction. Execution recalculates motions from the measured scene.

## 3.10 · Failure detection and recovery

[Assembly.run](../robotics/assembly.py) commits a placement only after
withdrawal and verification of the entire prefix. A retry keeps the
running world, previous bricks and elapsed time. [Recovery](../robotics/recovery.py)
logs the simulated time, brick, phase, cause and action. A shared budget
limits retries to two per placement and four per build. Changing the kind
of failure does not restart the 60 simulated second placement deadline.

| Observation | Response and limits |
| --- | --- |
| Missing grip after closing, or loss during transport for over 16 ms | Stop motion. With vertical jaws over the supply side, wait, open slowly, check the settled brick, check the upward escape and re-pick at its measured location. |
| Supply tipped, moving, obstructed, attached or outside the pickup area | Halt. No arbitrary grasp of a fallen brick near the build. |
| Residual horizontal error above 0.25 mm | Measure again and correct at 6 mm/s. Reject errors above 2 mm. |
| No connection after release | Only regrip a level, settled brick within 0.25 mm laterally and 0.3 mm vertically. If still loose, lift slightly and repeat insertion at 4 mm/s. |
| Unexpected contact during empty pickup descent | Stop. Check the current pose for persistent contact, settle and verify, then screen a vertical retreat before trying again. Halt during other motions or if blocked. |
| Earlier brick moves during empty descent | Allow a small connected displacement to settle for 250 ms. Require the complete prefix to pass again before retreat and fresh pickup planning. A detached brick triggers a survey when the arm is empty. A persistent shift in a connected support halts the build. |
| Press load above 4 N, stalled clock, tracking timeout, invalid state or operator cancellation | Latch a stop. **P** cannot resume an abandoned trajectory. **R** resets the scene. |

Run the [fault tests](../tests/test_recovery.py) with
`python -m pytest -q -s tests/test_recovery.py` in the project environment.
The drop demo applies opening torque to the jaw. The contact and disturbance
tests inject sensor readings to isolate the recovery logic. Separate tests cover static obstacles, spinning drops and a post-collapse checkpoint.

### Three more recovery cases

**Rotated drop.** For an upright brick, the gripper yaw is the measured
long-axis yaw modulo 180° minus 90°. The pickup offset rotates with the
jaw. Once above the destination, the wrist turns by the difference between
the pickup and placement orientations. The [spin demo](../simulation/drop_demo.py)
adds a short torque during free fall. In one run the brick settled at 147°
and the arm returned it to 90°. Sideways and upside-down bricks still
need a separate righting operation.

**Persistent obstruction.** [Approach routing](../robotics/routing.py)
checks the current scene before moving an empty arm. If the direct route
collides, it screens higher or lateral waypoints and a base-pan detour.
The post remains fixed throughout the demonstration. Unknown sustained
physical contact, a blocked grasp or an obstructed loaded transfer still
requires a stop. Detection during actual contact remains active.

**Collapsed build.** With an empty arm during pickup approach, withdrawal
or final settling, the supervisor can survey detached pieces. A newly
disconnected last brick still seated within the insertion tolerances can
be pressed again by reversing the withdrawal. For scattered pieces, wait
600 ms, verify the survivors and rebuild missing placements in dependency
order. Reject buried supports, attached clumps, tipped pieces, blocked jaws
and pieces outside the pickup regions. The [checkpoint](../simulation/repair_demo.py)
initializes two loose bricks and a stale completion count. It tests rebuilding
after collapse. It does not simulate the impact that caused the collapse.
No recovery action resets the world or writes a body pose.

### 3.11 · Compare the finished replica

The autonomous editor hands off both the unordered target and the generated
order. [Verification](../robotics/verification.py) computes measured poses in
the destination plate frame and evaluates all assignments of physical bodies
to target poses. Half turns are equivalent. The worst normalized angular or
position error determines the best assignment. Each live weld must join a
permitted support pair with the expected stud count, and every brick must
reach the plate through active welds. A bridge may have two geometric
supports even when the solver only needs one weld to the span.

After retraction, simulate 250 ms more under gravity. At 200 and 250 ms,
require a matching replica and quiet bodies below 1 mm/s and 0.02 rad/s.
Autonomous verification uses `Tolerance(mm=.5, degrees=1.)`. The distance
limit applies to all three dimensions. Supplied Phase 2 demonstrations
retain 1.5°. Intermediate placement checks still enforce 0.5 mm and 1.5°.
These are simulation checks over a short window.

### 3.12 · Test unseen targets

See the [benchmark report](benchmark.md) for the frozen targets, first
evaluation, repeat measurements and remaining failures. Five supply slots
are available. Accessibility, load, seating and final pose checks can still
reject a target within the nominal workspace.

## Choosing the grasp for each placement

The [grip profiles](../robotics/grasp.py) describe which faces the fingers
contact. Width spans 15.8 mm. Length spans 31.8 mm. Either can produce
a 0° or 90° placement. The target stores the brick pose independently of
the grasp. Robot instructions add a fifth field, `width` or `length`.

[AccessCheck](../robotics/access.py) screens both motions against the
remaining supply and the current prefix. For each possible ending grip
it keeps a feasible route to that wrist pose, trying the other previous
grip if the approach is blocked. It scores the minimum sampled distance
between the jaws and previously placed bricks during insertion, release
and lateral clearance, capped at 1 mm. Length gets a 0.5 mm penalty because
it slips more easily. The scores accumulate along a route. This heuristic
selects a grip within the first feasible construction order. It does not
exhaustively optimize all construction orders.

For neighbours touching along their long sides, the search first tries
the end of the row where the fixed jaw faces outward. This leaves room
for the small shift observed when the first brick is released. With only
0.2 mm of nominal clearance, reversing the order can change the result.

The simulated length grip opens to 0.35 rad. After closing, the torque
cap drops to 0.09 N·m during transport and insertion. The wrist turns
during transfer, the arm measures slip from a higher approach point,
and the last descent runs at 4 mm/s. The jaw opens to 0.30 rad before
the 1 mm sideways clearance move. The existing 4 N cutoff, active weld
checks and independent replica verification still apply. These values
are tuned for the simulation. They require physical calibration.

The [end-to-end tests](../tests/test_grasps.py) check both end faces
during transport, the release and withdrawal stages, absence of final
jaw contact and the final pose and connection checks on both grid axes.
