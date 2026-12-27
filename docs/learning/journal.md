# Development journal

These are selected debugging cases from Phases 1 and 2. Early readings describe development runs. The linked tests exercise the current implementation.

## Phase 1

### A collision before the first command

The arm started with four contacts even though nothing had moved. All four involved the rotating shoulder and the approximate pedestal I added because the upstream base lacked collision meshes.

The important clue was the signed contact distance. About 28 mm of penetration at startup pointed to overlapping geometry. Tuning the motors would only change how forcefully the system reacted to that overlap.

I reduced the collision box height from 44 mm to 14 mm. The shoulder cleared it and the initial contact count fell to zero. That leaves incomplete coverage of the real base. Keep that limitation in mind when planning low passes near the pedestal.

**Regression:** [test_follower_geometry](../../tests/test_simulation.py) checks that the initial pose has no contacts.

### A passing test hid a poor grasp

The first ordinary-block transfer ended 2.89 mm from the target. The acceptance limit was 3 mm. Looking at the block during descent revealed the fixed finger had tipped it before the jaw closed.

| Approach offset | What happened in the development run |
|---|---|
| 0 mm | The block shifted during descent. Final error was 2.89 mm. |
| 4 mm | It still moved before closing. Final error fell to about 1.4 mm. |
| 7 mm | It stayed level until closing. Final error fell to about 0.22 mm. |

The useful observation was **when the block first moved**. If it shifts before closure, inspect approach geometry. If it slips after lift, inspect grip force, contact locations and acceleration. The 7 mm setting belongs to this block. The shorter LEGO brick later needed a different approach.

**Try it.** Run `.\.venv\Scripts\python.exe -m pytest -q -s tests/test_block.py`. Compare the slow trial at 0.18 N·m with the weak-grip case at 0.14 N·m. A passing weak-grip test means the controller detected the expected failure.

### The keys worked, but the arm appeared stationary

Several letter keys also controlled MuJoCo visualizations. The replacement digits 0–5 could toggle geometry groups. A test that inspected joint angles alone missed the visibility issue.

Two more problems remained. Physics started paused, and rapid taps replaced earlier targets before the arm had time to move. Manual commands now resume physics and accumulate against the pending goal. The overlay shows measured and requested angles. Three quick presses of 6 reached −15° in the viewer test.

[Controller tests](../../tests/test_controller.py) check accumulated commands. Native viewer shortcuts still deserve a separate visual check after a viewer upgrade.

## Phase 2

### Too many contacts for two resting bricks

The initial aligned pair generated 320 contacts. Each of the three hollow tubes used twelve collision segments, and the lower faces of those segments rested on flat supports. A large part of the work came from representing flat contact many times.

Raising the collision rims by 0.08 mm left the outer walls carrying the resting load. Contact count fell to 32. That is a 90% reduction in contacts. We did not measure a corresponding speedup.

A smaller count alone says little about correctness. The [connection tests](../../tests/test_connections.py) repeated pressing, lifting and separation at 0.25, 0.5 and 1 ms timesteps.

### The top brick jammed

The 1.5 N insertion cutoff stopped a single-brick experiment. After the development threshold changed to 4 N, a third-layer trial still hit the cutoff. At that point the bottom of the incoming brick was about 30.39 mm above the table. Its intended height was 28.8 mm. The 1.59 mm difference was close to one stud height.

That suggested the brick was catching near the top of the studs. It was a diagnostic clue. The force reading alone could not identify the exact contact. I adjusted the final approach to account for measured support drift. The tower subsequently finished with a 3.58 N peak and 0.471 mm maximum position error.

**Keep the failed case useful.** When insertion stalls, record height, tilt, horizontal offset and which surfaces touch before considering another force-limit change. The 4 N setting has no physical calibration.

### The release caused the collision

The first brick seated and connected, then the moving jaw hit a neighbouring stud while opening. The controller stopped during release. I limited opening to 0.09 rad and moved sideways 1 mm to clear the fixed jaw before retracting.

[Assembly.verify](../../robotics/assembly.py) checks every placed brick after retraction. That catches an earlier layer disturbed by the latest move. The [stack and tower](../phase2.md) still exceed the proposed 1° orientation goal. Their current results are useful baselines for the next round of alignment work.

## Phase 3 · When the editor and simulator disagreed

| Symptom | What changed |
| --- | --- |
| Backspace cleared the view but adding bricks failed. | Reset the editor records and bonds as well as MuJoCo. Detect a clock reset even if the viewer consumes the key. Press **6** to build again. |
| A design fit the editor but extended past the robot plate. | Both scenes now share 64 stud positions. Moving or rotating a held brick checks its entire footprint. |
| A settled Space drop could not be planned. | Read the actual pose and support geometry. The editor displays placed and connected counts separately. |
| A fallen brick appeared to support another brick. | The old drop coordinates were stale. **Delete** now checks active bonds and live vertical contacts. |

The [editor tests](../../tests/test_editor.py) give a loose brick horizontal
velocity, let gravity take it off a tower, then delete it and verify both
remaining layers.

## Phase 3 · Dropping a brick on purpose

The [drop demo](../../simulation/drop_demo.py) waits until the brick bottom
is 10 mm above the table and adds 0.2 N·m of opening torque for 30 ms.
The arm sees finger contacts disappear. In the first trial, it stopped the lift
correctly and the brick settled upright. Opening the jaw at the usual speed
then triggered a tracking timeout.

Position alone was misleading. The jaw was only about 0.0013 rad from its
command, but still moving at about 0.146 rad/s. Completion requires speed
below 0.02 rad/s. Waiting 250 ms and opening at 0.25 rad/s let the arm
retreat, locate the brick roughly 0.6 mm from its original centre and
complete the placement. The original tracking limits remain in force.

The [recovery tests](../../tests/test_recovery.py) also disable a weld
during release. The simulated connection manager now discards stale entries
when MuJoCo reports the weld inactive. Otherwise a disconnected brick could
look connected to the controller.

## Phase 3 · Two ways to miss a placement

A development stack showed about 0.02° tilt on the first brick under load,
then approximately 0.57° after withdrawal. An apparently flat press could
still leave a tilted support. Faster insertion hit the 4 N cutoff in several
trials. Changing the jaw torque and pickup height did little for the tilt.

A small lateral movement during compression helped. Applying 0.2 mm at
every layer produced 0.69 mm error on the development tower. Applying it
only at the first brick-on-brick interface gave 0.397 mm and 0.993°. The
controller uses that adjustment for a width grip on a single parallel support. The change
also let the scattered two-brick checkpoint pass at about 0.74°. These are
empirical simulator settings. See the [benchmark](../benchmark.md) for
how well the change generalized.

### Clearance during withdrawal

The moving jaw struck a lower brick when opening over a perpendicular
support. In a centred development pair, 0.08 and 0.09 rad openings hit
the support during clearance. Both 0.06 and 0.07 rad succeeded. For a width grip, the planner and controller now use 0.06 rad over
purely crossed supports and 0.09 rad otherwise. The end grip needs 0.30 rad.

## Phase 3 · Picking up a brick by its ends

The 31.8 mm grip passed the initial lift and transfer test, then slipped
during the longer motion to the plate. One reason the full cycle matters
is the moving jaw's angle. More squeeze can push the brick down. With a
0.09 N·m carrying limit, a turn during transfer and 4 mm/s seating, the
arm completed end-grip placements at both 0° and 90°. Maximum final
position error in those two single-brick trials was 0.217 mm.

A second issue appeared in a tight row. The first brick shifted toward
the fixed finger. The second hit it during descent. Placing the first
brick at the other end put that shift on the outside of the row.
Run `python main.py --grip-demo` and press **P** to see a mixed-grip plan.


## Phase 3 · What the benchmark taught us

The [first exposure](../benchmark.md#results) verified 14 of 20 positive
layouts. After recovery and insertion changes the replay reached 17.
Reducing the jaw opening over crossed supports brought it to 18. The
staircase missed the angle limit and the five-brick build missed both
pose limits. Half the positive cases were single bricks.

The [dual-grip follow-up](../benchmark.md#follow-up-with-both-grip-orientations)
kept the same 18 passes. Its most interesting result sits outside that
denominator. The old width-only obstruction test, `blocked-24`, succeeded
using width then length. We kept the original labels so you can compare
the runs and see which assumption changed.

## Phase 4 · A fitted pose can still jam

In the centered pickup experiment, the camera initially placed the
held brick bottom about 0.23 mm above the simulator reference. This
made the commanded descent too deep and triggered the 4 N force abort.
A 0.3 mm clearance let the centered single placement pass. The same
allowance did not solve the multi-brick failures. Keep the original
force limit and inspect the pose, pressure, and release traces together.
The [live replay](../phase4.md#45--camera-driven-assembly) records the outcomes.

Sampling throughout motion did not by itself eliminate insertion failures.
A second low camera correction reduced the frozen camera-guided replay from
three verified layouts to zero and was removed. The target detector improved
after fitting complete silhouettes instead of relaxing the per-brick clipping
rules. The first clipping experiment admitted wrong layouts.
[Phase 4 follow-up](../phase4.md#always-on-simulation-and-silhouette-recovery)

The paired wrist cameras helped the saved five-brick build reach final
verification. On the archived 23 difficult layouts they verified one
build, compared with two for the diagonal wrist rig. The successful
focused case did not predict performance across the full replay.
[Replay results](../phase4.md#expanded-scan-pose-and-recovery-checks)

## Phase 4 · A connected replica can still fail verification

An early five-brick replay connected the fourth brick and stopped when
too few views agreed on the first brick in the placed prefix. Later
support-aware checks reached all five placements. The final check still
halted at 0.446 mm and 1.144°, beyond the 1° limit. The optional repair
screen then rejected grips that lost the top brick or moved a support in
the rehearsal, leaving all five connections in the live simulation.
[Occlusion replay](../phase4.md#verify-a-support-hidden-from-overhead) and
[repair outcome](../phase4.md#recover-from-a-failed-camera-guided-placement)

## Phase 4 · Playback slows when every camera is rendered

The single-window build rendered the full rig during motion, and the
sidebar repeated cached perception frames. Display-only previews and
selective full-resolution captures reduced the same single-brick RGB
replay from 32.81 to 17.81 wall seconds after the supply animation. Both
runs used 20.08 simulated seconds and recorded 19 held-brick observations.
This measures local playback on one simulated layout. The replay logs
are under `builds/wrist-replay/workcell-playback-*.log`.

The camera stream regression checks that a checkpoint renders only the
requested views, reuses a capture from the same instant and still
refreshes tracking at its next sampling interval.
[Camera stream tests](../../tests/test_vision_assembly.py)

## Phase 4 · A second camera failure during recovery

The arm could return a brick to stock and still halt on the first
failed camera capture there. A fault injection now drops that capture
after staging. The arm clears the view, obtains two fresh agreeing
observations and completes the re-pick in simulation. A separate
injection drops verification after stud engagement. The arm rechecks
the connected brick in place.

An injected timeout on the second placement also exercises the manual
recovery path. Moving that brick to stock preserves the first
connection, and the next attempt verifies the completed replica.
[Fault-injection tests](../../tests/test_adaptive_recovery.py)
[Recovery controls](../phase4.md#resume-a-paused-camera-guided-build)

## Phase 4 · A flat T caught a stud before seating

In the flat T at `(0, 0, 0, 0)` and `(3, 0, 0, 90)`, the
end-gripped brick contacted a plate stud during final alignment. The
held brick started that descent about 12.6 mm above its seating height.
For this kind of long end-grip descent, the controller now
takes the final RGB observation higher and hands the remaining descent
to the guarded press. Other end-grip approaches retain their close
alignment when their measured height permits it.

The exact replay verified at 0.185 mm and 0.296° with a 2.24 N peak.
[Regression case](../../tests/test_adaptive_recovery.py)

## Phase 4 · A corner brick lost its close alignment check

The first brick at `(-3, -2, 0, 90)` seated on its own but failed
when the plan included an upper brick. The multi-brick checkpoint was
almost level with the initial hover, so the controller skipped the last
RGB check and missed drift before seating. A base brick with an exposed
plate edge and no touching neighbor now uses the 2.4 mm checkpoint that
already worked for the single-brick build.

The two-brick corner regression kept the planned width grip and verified
at 0.225 mm and 0.608° with a 3.15 N peak in simulation.

In a separate flat pair at `(2, 1)` and `(2, 3)`, the end-gripped
brick needed room to correct sideways beside its neighbor. The arm
now corrects from the 3.5 mm wrist checkpoint for this approach and
finishes the descent under the force guard. The pair verified at
0.216 mm and 0.604° with a 2.62 N peak in simulation.
[Regression case](../../tests/test_adaptive_recovery.py)

## Phase 4 · Simple scan-to-build replay

The bridge stopped at the second support after earlier alignment
corrections exhausted its seating retry. Camera-guided builds now track
hover corrections separately and bound the total per brick. The bridge
replay recovered both supports and verified with a 3.22 N peak.

The mirrored edge pair needed more room to correct above a long seam.
The wrist rose 0.1 mm while the jaw opened from its measured angle,
unloading the fingers. The arm could then recover a loose placement
without removing the adjacent brick.
[Workflow replay](../../benchmarks/simple_workflow.py)

## Phase 4 · Rehearse seating with RGB feedback

`--vision-only-seating` rehearses a bounded press and one camera-guided
retry. Two settled RGB captures check pose, movement and the mating gap
at shared studs. The simulation retains its independent 4 N abort.

The single brick, flat T and crossed stack verified in simulation. An
intentionally shortened press exercised the unload and retry. A corner
stack paused when the top brick exceeded the visual pose tolerance.
[Focused checks](../../tests/test_visual_seating.py)

## Phase 4 · Restoring alignment with a diagonal wrist view

The first crossed-stack replay with the diagonal gripper-gap camera hit the 4 N stop. A fixed-camera cross-check of the base placement's lateral correction let the same stack verify at 0.353 mm and 0.892° in simulation. The focused checks covered all four camera names, a blocked tray slot, an empty jaw, an unconfirmed lift and a short press retry. [Four-camera rehearsal](../phase4.md#four-camera-vision-only-rehearsal)
