# Two code paths to follow

## Phase 1 · Press 6 in manual mode

1. [main.py](../../main.py) queues the key. `manual_command` subtracts 5°
   from shoulder pan. Rapid taps accumulate against the pending goal.
2. [Controller.move](../../robotics/controller.py) validates joint limits.
   `trajectory` creates smooth targets. `start` checks the path for collisions.
3. On each tick, `Controller.update` writes the next target to `ctrl`.
   [Simulation.step](../../simulation/environment.py) limits torque and advances
   physics. The measured angle lives in `qpos`.

**Try it.** Press 6 three times quickly. Watch the target reach −15° while
the measured angle catches up. [The regression test](../../tests/test_controller.py)
also checks that tapping from pause starts motion.

## Phase 2 · Follow a brick from editor to robot

1. [Editor.release](../../simulation/editor.py) drops a brick. Enter adds a
   press. Space leaves gravity to act alone.
2. [Connections.update](../../simulation/connections.py) checks alignment,
   contact and pressure duration before activating a weld.
3. The period key calls `Editor.instructions`. A saved row
   `[1, 0, 90, 2]` becomes `(1, 0, 2, 90)` for the robot. Notice that
   layer and rotation swap places. Placement order stays unchanged.
4. [Assembly.run](../../robotics/assembly.py) yields after each physics step
   so the viewer can pause between steps. After retraction, `verify`
   checks every placed brick, including earlier layers.

**Try it.** Compare the [stack and bridge](../phase2.md) in the viewer.
Find where `run` measures the supports before lowering the final brick.
