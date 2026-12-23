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

## 4. Trace an editor build into the robot

1. [Editor.release](../../simulation/editor.py) gives the brick back to physics. Enter adds a press. Space leaves the brick free.
2. `layout` checks the live pose and connection before returning the saved representation. `instructions` converts `[1, 0, 90, 2]` to `(1, 0, 2, 90)`. Layer and yaw change places. Brick order stays the same.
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

## Phase 3 · From editor to benchmark

Press **4** to follow [from_editor](../../simulation/planning.py) through
dependency search, sampled clearance and simulated stability checks.
The viewer receives the target and the proposed order separately.
[Assembly.run](../../robotics/assembly.py) executes one placement at a time.
During final settling, [confirm](../../robotics/verification.py) compares
the physical result to the original target.

Run **--collapse-demo** and watch the count go from two to zero. The
checkpoint contains stale progress. The survey finds no connected
survivors. Both loose bricks must go through pickup, lift and verification
again. The [replica tests](../../tests/test_replica.py) check that both
bodies actually reached the transfer stage.
