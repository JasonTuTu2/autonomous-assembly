# Phase 3 benchmark

## What was tested

The [development set](../benchmarks/development.json) and [held-out set](../benchmarks/heldout.json)
contain unordered grid poses and supply slot indices. The planner receives
the target geometry, never a reference construction order. Each case starts
from a fresh MuJoCo scene. The [runner](../benchmarks/run.py) invokes the same
dependency, stability, access and physical execution code as autonomous mode.
The benchmark starts at the grid target, so it excludes editor interaction.

Twenty positive cases include ten single bricks and ten multi-brick builds.
Eight single-brick targets were sampled without replacement using seed 31012.
Two slot orders exercise different pickup positions. Four separate negative
controls test unsupported, overlapping, out-of-bounds and jaw-blocked targets.
No failed positive case is removed from the denominator.

## Results

| Run | Verified builds | Rejected controls | Change |
| --- | ---: | ---: | --- |
| [First exposure](../benchmarks/first-run.jsonl) | 14/20 (70%) | 4/4 | Initial independent verifier |
| [Replay](../benchmarks/replay.jsonl) | 17/20 (85%) | 4/4 | Recovery changes and lateral insertion compensation |
| [Final replay](../benchmarks/final.jsonl) | 18/20 (90%) | 4/4 | Narrower release for crossed supports |

Only the first run measures previously unseen performance. Subsequent runs
reuse the same targets. The 90% goal applies to autonomous assembly success.
This small, single-brick-heavy sample cannot establish general reliability.

The final replay planned 20/20 positive layouts. Median planning time was
0.94 s. Median execution time was 9.69 s of wall time and
21.68 s of simulated time. Five parallel workers shared the computer.
Wall times include contention and should not be used to infer a hardware cycle time.
Successful builds had worst horizontal error 0.3351 mm and worst
orientation error 0.99897°. Acceptance also requires 3D error within
0.5 mm, valid stud connections and stability after retraction.

The final replay recorded 0 failed grasps, 0 failed insertions,
0 collision events and 0 retries. These event counts describe
controller faults. A final pose error is scored as a failed build even if the
insertion connected. Dedicated [recovery tests](../tests/test_replica.py)
exercise faults that may never arise in undisturbed benchmark scenes.

## Final replay by layout

| Layout | Bricks | Plan (s) | Sim (s) | XY (mm) | Angle (°) | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| tower-1 | 3 | 1.561 | 38.8 | 0.33511 | 0.99897 | Pass |
| stairs-2 | 3 | 1.417 | 38.48 | 0.12141 | 1.44511 | Failed |
| bridge-3 | 3 | 1.552 | 38.917 | 0.08804 | 0.29407 | Pass |
| overhang-4 | 2 | 1.123 | 26.417 | 0.11646 | 0.76969 | Pass |
| cross-5 | 2 | 1.102 | 29.249 | 0.17743 | 0.93020 | Pass |
| independent-6 | 2 | 1.002 | 27.035 | 0.09393 | 0.57260 | Pass |
| four-7 | 4 | 3.234 | 52.465 | 0.22131 | 0.72321 | Pass |
| five-8 | 5 | 3.657 | 64.69 | 0.47165 | 1.40978 | Failed |
| rotated-9 | 1 | 0.479 | 16.615 | 0.11012 | 0.61631 | Pass |
| offset-10 | 1 | 0.511 | 14.581 | 0.08902 | 0.57399 | Pass |
| pair-11 | 2 | 1.139 | 26.874 | 0.21628 | 0.59722 | Pass |
| cross-12 | 2 | 1.192 | 29.406 | 0.14323 | 0.98698 | Pass |
| random-13 | 1 | 0.876 | 13.958 | 0.08456 | 0.56583 | Pass |
| random-14 | 1 | 0.582 | 14.494 | 0.09098 | 0.56973 | Pass |
| random-15 | 1 | 0.398 | 13.937 | 0.08549 | 0.57131 | Pass |
| random-16 | 1 | 0.627 | 16.939 | 0.10988 | 0.59449 | Pass |
| random-17 | 1 | 0.549 | 13.929 | 0.08689 | 0.56937 | Pass |
| random-18 | 1 | 0.589 | 16.8 | 0.11033 | 0.60036 | Pass |
| random-19 | 1 | 0.457 | 14.268 | 0.09160 | 0.56908 | Pass |
| random-20 | 1 | 0.631 | 14.086 | 0.08568 | 0.57179 | Pass |
| unsupported-21 | 1 | 0.0 | — | — | — | Rejected |
| overlap-22 | 2 | 0.0 | — | — | — | Rejected |
| outside-23 | 1 | 0.202 | — | — | — | Rejected |
| blocked-24 | 2 | 1.508 | — | — | — | Rejected |

## Failed positive layouts

- **stairs-2** — structure disturbed: Final pose error 0.145 mm, 1.445 deg
- **five-8** — structure disturbed: Brick 5 displaced (0.52 mm, 1.41 deg)

A missing measurement means execution stopped before a complete pose set
was available. Failed retraction checks use the last measured pose. The
[summary command](../benchmarks/summary.py) verifies dataset coverage and
recomputes statistics from the JSON lines. See the [run instructions](../README.md).

## Follow-up with both grip orientations

The [dual-grip run](../benchmarks/dual-grip.jsonl) retained 18/20 verified
positive layouts. The planner selected width for those targets. The same
staircase and five-brick errors remain. The original negative control
`blocked-24` depends on the old width-only gripper policy. The new planner
used width then length and verified both adjacent bricks. The other three
negative controls were rejected. The original labels and historical scores
remain unchanged for comparison.

Separate mixed-grip tests on perpendicular rows confirmed release, complete
withdrawal and stability. Worst measured 3D error across those two builds
was 0.218 mm. Worst angular error was 0.603°. Peak press was 3.59 N.
These results cover the simulated SO-101 and the current 2×4 geometry.
