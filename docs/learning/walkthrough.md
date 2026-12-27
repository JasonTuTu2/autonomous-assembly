# Follow the code from a keypress to a brick placement

Read one experiment at a time. Each Python block is self-contained. From the repository root in PowerShell, start `.\.venv\Scripts\python.exe` and paste one block, including the blank lines after loops. Alternatively, run it as a temporary script in the repository root.

## 1. Watch the servo chase a moving command

Open [main.py](../../main.py) at `manual_command`. A viewer callback puts a key in a queue. The main loop takes it out, restores any geometry visibility changed by the number key and requests a move. The queue keeps input handling separate from stepping the physics.

Three values explain what you see on screen.

| Value | Meaning | Where it changes |
|---|---|---|
| `arm.goal` | Final requested angles | `Controller.start` accepts a path |
| `sim.data.ctrl` | Current servo targets | `Controller.update` advances one sample |
| `arm.positions` | Measured joint angles copied from `qpos` | MuJoCo integrates motion |

**Predict first.** If you tap 6 once, which value reaches −5° immediately?

```python
from main import manual_command
from robotics.controller import Controller
from simulation.environment import Simulation
import numpy as np

sim = Simulation()
arm = Controller(sim)
manual_command(arm, ord("6"))
for tick in range(1, 601):
    arm.update()
    sim.step()
    if tick in (50, 178, 355, 600):
        angles = [arm.goal[0], sim.data.ctrl[0], arm.positions[0]]
        print(tick, np.round(np.rad2deg(angles), 3), arm.busy)

```

| Tick | Goal | Current command | Measured | Busy |
|---:|---:|---:|---:|---|
| 50 | −5° | −0.112° | −0.088° | Yes |
| 178 | −5° | −2.513° | −2.448° | Yes |
| 355 | −5° | −5° | −5.003° | Yes |
| 600 | −5° | −5° | −5° | No |

At tick 355 the controller just issued its final target. On a later update it checks both speed and position. See [controller.py](../../robotics/controller.py) for the completion test and [environment.py](../../simulation/environment.py) for the torque limits.

**Try it.** Call `manual_command` three times before the loop. While a move is pending the next tap uses `arm.goal`, so the requested angle accumulates even when physics has yet to advance.

## 2. Find the point the inverse solver targets

A pose includes position and orientation. [Kinematics.vertical](../../robotics/kinematics.py) solves for the gripper body origin. The default `forward` result includes one more transform to the named site `gripperframe`.

```python
import numpy as np
from robotics.kinematics import Kinematics
from simulation.environment import Simulation

kin = Kinematics(Simulation().model)
q = kin.vertical([.20, .04, .114], np.zeros(5))
print(np.round(np.rad2deg(q), 2))
for tool in (np.eye(4), None):
    print(np.round(1000 * kin.forward(q, tool)[:3, 3], 2))

```

One solution in degrees was `[-14.00, -7.45, 34.52, 62.93, -11.21]`. The identity transform leaves the body origin at **(200, 40, 114) mm**. The site is at **(192.10, 39.78, 15.87) mm**. The joint angles never changed. If an IK check seems off by a whole finger length, check the reference frame before changing the solver.

## 3. Observe a connection forming

[Bench.step](../../simulation/brick_lab.py) applies external forces, advances physics, then calls [Connections.update](../../simulation/connections.py). Negative force presses down. This isolated experiment uses two free bricks.

```python
from simulation.brick_lab import Bench

b = Bench()
for label, steps, force in [("settle", 240, 0), ("brief", 4, -.18),
                            ("rest", 100, 0), ("press", 100, -.18),
                            ("lift", 100, .06)]:
    for _ in range(steps):
        b.step(upper=force)
    print(label, sum(b.connections.held.values()), round(b.data.qpos[2]*1000, 2))

```

The last two columns show engaged studs and lower-brick height in millimetres. The brief pulse lasts 2 ms. It leaves zero studs connected. The longer press engages eight. After 50 ms of upward force on the upper brick, the lower brick has risen about **3.93 mm**. The index 2 refers to the first free body's Z coordinate in this bench only.

## 4. Trace a manual editor build into the robot

1. [Editor.release](../../simulation/editor.py) gives the brick back to physics. Enter adds a press. Space leaves the brick free.
2. `layout` checks the settled poses and geometric support. Press **.** for manual replay. `instructions` converts `[1, 0, 90, 2]` to `(1, 0, 2, 90)`. Layer and yaw change places. Brick order stays the same.
3. [Assembly.run](../../robotics/assembly.py) is a generator. Each call to `next` advances until the next `yield`, letting the viewer pause and resume the sequence.
4. `line` uses [straight](../../robotics/motion.py) to interpolate Cartesian motion. `advance` monitors contacts during execution. `verify` rechecks every placed brick after the jaw retracts.

## 5. Reproduce the force calculation

This runs one full simulated placement. The code saves the pose when the contact reading reaches a new maximum. A separate state with zero velocity gives the gravity term. `mj_jac` asks how a point would move if it were rigidly attached to the gripper. This is an analysis assumption only. The simulated brick remains free to slip.

```python
import mujoco
import numpy as np
from robotics.assembly import Assembly

trial = Assembly()
sim = trial.sim
m, d = sim.model, sim.data
sim.paused = False
peak = 0.
for _ in trial.run():
    if trial.peak_press > peak:
        peak = trial.peak_press
        q = d.qpos.copy()
        measured = d.actuator_force[:5].copy()

still = mujoco.MjData(m)
still.qpos[:] = q
mujoco.mj_forward(m, still)
point = still.body("part0").xpos.copy()
J = np.zeros((3, m.nv))
mujoco.mj_jac(m, still, J, None, point, m.body("gripper").id)
gravity = still.qfrc_bias[:5]
reaction = peak * J[2, :5]
print("N", round(peak, 3), "point mm", np.round(1000*point, 2))
print("joint | Jz | gravity | reaction | static | actuator")
for i in range(5):
    print(m.joint(i).name, np.round([J[2,i], gravity[i], reaction[i],
          gravity[i]-reaction[i], measured[i]], 4))

```

The first five columns of the Jacobian correspond to the arm joints. The jaw and free brick have separate coordinates. Compare the wrist and shoulder results with the [worked torque calculation](math.md). The difference between the estimate and actuator reading is the most useful part of this experiment.

## Phase 3 · Autonomous assembly planning

Press **4** in the editor to build the current design. You can go straight
from editing to planning without saving or loading. **5** previews a
structural order and exports the target. **4** also checks whether the
SO-101 can perform each move.

### Try a free drop

Run `python main.py --editor`. Press **6**, then **Space**. Let the brick
settle. You can have one placed brick and zero connected bricks. Press
**4** to see whether the robot can build it. The editor accepts a settled,
upright, supported design on the shared 8×8 plate. The robot must press
the brick and verify its connection. Autonomous builds use up to five
supply slots. Manual **.** replay preserves your order for up to three.

**−** saves the manual order to `builds/target.json`. **=** reloads it.
**5** writes the unordered design to `builds/phase3.json`. Each save
replaces its own file. To compare the two planning modes on that export,
run `python main.py --plan` and then `python main.py --check`. The second
command also screens the arm paths.

### Work through a three-brick bridge

Imagine you placed pillar B first, then pillar A, then the span C.
[Target extraction](../../simulation/target.py) reads the settled brick
poses relative to the plate and discards the placement order. Each
horizontal grid step is 8 mm and each layer is 9.6 mm high.

```text
       ┌───────────┐
       │     C     │       layer 1
 ┌─────┴─────┬─────┴─────┐
 │     A     │     B     │ layer 0
 └───────────┴───────────┘
      y = −2      y = +2
```

**Predict first.** Which brick must go last? Could either pillar go first?

```python
from planning.structure import Brick, Target
from simulation.planning import structural_plan

# Each pose is (x, y, layer, yaw in degrees).
a = Brick(0, -2, 0, 90)
b = Brick(0,  2, 0, 90)
c = Brick(0,  0, 1, 90)
target = Target((b, a, c))
plan = structural_plan(target, robot=True)
print(plan.instructions())
```

Each pillar shares four studs with C. The [dependency graph](../../planning/sequence.py)
therefore has two arrows, A → C and B → C. Of six possible orders, only
**A → B → C** and **B → A → C** satisfy both dependencies.

The planner chooses A first even though B came first in the input.
The fifth value in each instruction is the grip. All three use `width`.

### How the planner chooses

1. **Search.** Depth-first search tries one available brick at a time.
   If no remaining move works, it backs up to the last choice and tries
   another branch. This is called *backtracking*.
2. **Check access and choose a grip.** [AccessCheck](../../robotics/access.py)
   uses inverse kinematics to find joint angles along the motion from
   pickup through withdrawal. It tests both width and length grips,
   rejects collisions and scores jaw clearance. Width wins close calls
   because the end grip is more prone to slipping.
3. **Check stability.** [StabilityCheck](../../simulation/planning.py)
   presses the proposed brick in a separate MuJoCo scene. The entire
   partial build must stay connected and settle in the expected poses
   before search continues.

**Try it.** Run `python main.py --grip-demo` and press **P**. Watch why
the second brick needs an end grip. A finger gripping across the width
would have to fit into the 0.2 mm gap beside the first brick.

### How the robot checks its work

[Assembly.run](../../robotics/assembly.py) measures each brick again after
transport. If the target X coordinate is 210 mm and the brick arrives at
208.8 mm, the controller requests a +1.2 mm correction and measures again.
After release and withdrawal, it rechecks every placed brick. A failed
grasp can trigger a bounded retry, as the next experiment shows.

Finally, [confirm](../../robotics/verification.py) compares the settled
replica with the original target. Identical bricks can swap identities.
Their poses must match within 0.5 mm and 1°, with valid connections and
a stable structure. The controller checks all placed bricks after each
withdrawal using a 1.5° limit. The stricter 1° final check and low-speed
checks must pass at both 200 and 250 ms after the last withdrawal.

**Watch the motion.** Press **P** to run or pause a build. **9** switches
between 1× and 4× playback. In [main.py](../../main.py), look for
`16 * playback`. Fast mode runs 64 physics steps per viewer update.
Each step still represents 0.5 ms. **X** cancels the build and **R**
resets it at 1×. In the editor, **9** lifts the selected brick instead.

## Phase 3 · Follow a failed grasp

Run `python main.py --drop-demo` in the activated environment and press **P**.
Trace one failure through [Assembly](../../robotics/assembly.py).

1. `advance` steps the controller and physics. During lift, `check_state`
   samples finger contacts every few milliseconds. Brief gaps are tolerated.
2. A sustained gap raises a typed fault. This unwinds the current motion
   so the old lift cannot keep issuing commands.
3. `run` catches the fault for the current brick. `recover_pick` stops the
   robot, checks where the jaws are, spends a retry and opens slowly.
4. `check_supply` reads the fallen brick's position, tilt, motion and clearance.
   `retreat` samples the escape path in private simulator data.
5. `place` starts again with a fresh pickup point. Only `verify` advances
   the completed count after checking all placed bricks.

Watch the simulated timestamps in the console. The clock and the other
bricks survive the retry. Pressing **R** explicitly starts a new world.

### Compare two recovery decisions

Run each demo with **P** and watch the terminal for the cause and action.

| Command | What to look for |
| --- | --- |
| `python main.py --spin-demo` | The fallen brick changes yaw. The wrist turns to grip across the new width before picking it up again. |
| `python main.py --obstacle-demo` | The post stays fixed. [Approach routing](../../robotics/routing.py) checks alternate paths in a copy of the scene before moving the empty arm. |

## Phase 3 · From recovery to the benchmark

Run `python main.py --collapse-demo` and press **P**. Watch the count
go from two to zero. This demo starts after the collapse, with stale
progress saved in a checkpoint. The survey finds no connected
survivors. Both loose bricks must go through pickup, lift and verification
again. The [replica tests](../../tests/test_replica.py) check that both
bodies actually reached the transfer stage.

Run `python -m benchmarks.summary` to read the three archived Phase 3
runs. Compare them with the [dual-grip follow-up](../benchmark.md#follow-up-with-both-grip-orientations).
Which layout became possible when the gripper could change orientation?

## Phase 4 · Follow RGB into a robot move

Run the editor from PowerShell:

```powershell
.\.venv\Scripts\python.exe -m simulation.live_vision --vision-only-seating
```

Press **6**, **Enter**, then **V** for a one-brick build. The current editor uses up to five known 2×4 bricks on an 8×8 stud plate.

1. **Capture the design.** **V** freezes the overhead and two opposing oblique RGB views with their calibration. The scan preview shows three inputs and three mask overlays. The scan folder stores `capture.npz`, `preview.png`, `scan.log` and, when the layout is accepted, `target.json`. [Editor handoff](../../simulation/live_vision.py)
2. **Find bricks and recover the grid.** YOLO instance segmentation runs on the AMD GPU through ROCm in Ubuntu WSL. It proposes masks in individual images. Calibrated geometry associates the views and uses known brick dimensions to estimate grid position, layer and yaw. The scanner can try other model checkpoints or recover from colored silhouettes. If the mask-based and silhouette layouts disagree, it withholds the target. `target.json` is an unordered list of `(x, y, layer, yaw)` rows. [Scan pipeline](../../perception/scan_preview.py)
3. **Choose order and grips.** Shared studs define support dependencies. The planner searches orders, checks partial-build stability in a separate simulation and screens arm access. It chooses width or length grips and prefers placing a brick before opposing neighbors enclose it in camera-guided builds. The supply animation moves display copies into pickup positions. [Planner](../../simulation/planning.py) · [Access check](../../robotics/access.py) · [Workcell](../../simulation/live_workcell.py)
4. **Plan and execute the motion.** Routing screens approach, lift, transfer, descent and retreat paths and can try a detour. Inverse kinematics converts wrist position and orientation into joint angles. The controller sends smooth joint targets and monitors tracking. MuJoCo supplies simulated joint feedback and collision physics. [Routing](../../robotics/routing.py) · [Kinematics](../../robotics/kinematics.py) · [Controller](../../robotics/controller.py)
5. **Check pickup and refine alignment.** In four-camera mode, the editor's three fixed views also cover the tray. They check stock pose and visible jaw clearance before descent. Measured jaw position and RGB-confirmed lift gate transfer. Fixed views estimate slip, and the diagonal `gripper-gap-camera` refines alignment near the studs. These checks use color and known geometry. [Pickup and wrist fitting](../../simulation/vision_assembly.py)
6. **Seat, release and verify.** Vision-only seating uses a bounded press and one RGB-guided retry while the brick is still held. Two fresh observations after release check pose, tilt, mating gaps and movement. If evidence is insufficient, the arm pauses before using that brick as a support. It returns home after final verification. MuJoCo independently enforces the 4 N simulated stop. [Assembly loop](../../robotics/assembly.py) · [Visual verification](../../robotics/visual_verification.py)

| Launch mode | What happens after the scan |
| --- | --- |
| Default | Simulator-assisted rehearsal and playback. |
| `--camera-guided` | RGB pickup and alignment, with MuJoCo contact and stud engagement for seating and recovery. RGB checks the placed prefix and simulator checks confirm the final result. |
| `--vision-only-seating` | Exactly four cameras. RGB and measured jaw position guide pickup and alignment. RGB gates seating retries and placement verification. |

The terminal and `build.log` report planning and assembly. Use **Scan result** to reopen the preview and **Back to design** to edit after a build. In the regular `--camera-guided` recovery pause, **P** rechecks the replica and **S** can move eligible stock in simulation. [Recovery controls](../phase4.md#resume-a-paused-camera-guided-build)

The editor and arm still run in MuJoCo. Phone capture, camera calibration, and read-only SO-101 diagnostics have separate bench commands. A recorded four-camera run can replay the same observations through the simulation. [Hardware bench setup](../hardware.md)
