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
| Earlier brick moves during empty descent | Allow a small connected displacement to settle for 250 ms. Require the complete prefix to pass again before retreat and fresh pickup planning. A broken support or persistent shift halts the build. |
| Press load above 4 N, stalled clock, tracking timeout, invalid state or operator cancellation | Latch a stop. **P** cannot resume an abandoned trajectory. **R** resets the scene. |

Run the [fault tests](../tests/test_recovery.py) with
`python -m pytest -q -s tests/test_recovery.py` in the project environment.
The drop demo applies opening torque to the jaw. The contact and disturbance
tests inject sensor readings to isolate the recovery logic. They do not
establish that the arm can escape a physical jam or repair a collapsed tower.

## Remaining work

Execution currently covers three supply slots, the central 8×8 studs and
one top-down grasp family. Larger targets up to five bricks can be checked
structurally. Replanning after a disturbance is limited to recalculating
the next motions with intact supports. Independent final target matching
and the unseen-build benchmark remain open. The existing per-placement
check uses 0.5 mm and 1.5°. The Phase 3 goal is 1°.
