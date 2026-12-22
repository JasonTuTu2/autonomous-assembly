# Phase 3 · First structural planner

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
It reads the measured poses and active connections from MuJoCo. A loose or
held brick cannot become a target. The snapshot keeps continuous poses and
the actual welds separate from the geometric support graph.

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

## What remains

The arm can attempt the generated order with the existing Phase 2 controller.
The robot currently has three supply slots. A structural plan for four or
five bricks remains available through **5**. Phase 3.7 will need to test
approach, held-brick clearance, insertion and retraction before committing
to a branch. Full recovery, order-independent replica verification and
unseen-structure benchmarks are still open.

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
