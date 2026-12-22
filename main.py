"""Run the manual workbench, block transfer or brick contact lab."""
import argparse
from queue import SimpleQueue
from time import perf_counter, sleep

import mujoco.viewer
import numpy as np

from robotics.block import BlockTrial
from robotics.controller import Controller
from simulation.environment import Simulation


def manual_command(robot, key):
    if key == ord("H"):
        robot.home()
    elif key == ord("G"):
        goal = robot.sim.data.ctrl.copy()
        goal[5] = 0 if goal[5] > .3 else .6
        robot.move(goal)
    elif key in map(ord, "12345ASDFJ"):
        keys = "12345ASDFJ"
        index = keys.index(chr(key))
        goal = robot.sim.data.ctrl.copy()
        goal[index % 5] += np.deg2rad(5 if index < 5 else -5)
        robot.move(goal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--block", action="store_true", help="Run a free block transfer")
    modes.add_argument("--bricks", action="store_true", help="Inspect and test two free bricks")
    args = parser.parse_args()
    if args.bricks:
        from simulation.brick_lab import run_lab
        return run_lab()
    trial = BlockTrial() if args.block else None
    sim = trial.sim if trial else Simulation()
    robot = trial.robot if trial else Controller(sim)
    sequence = trial.run() if trial else None
    keys = SimpleQueue()
    print("Paused. P run/pause | R reset | X stop", flush=True)
    if not trial:
        print("1-5 / ASDFJ jog joints | G toggle jaw | H home", flush=True)
    with mujoco.viewer.launch_passive(
        sim.model, sim.data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.18, 0, .12]
            viewer.cam.distance = .78
            viewer.cam.azimuth = 105
            viewer.cam.elevation = -26
            viewer.opt.geomgroup[3] = 0
        deadline = perf_counter()
        while viewer.is_running():
            with viewer.lock():
                while not keys.empty():
                    key = keys.get()
                    if key == ord("P"):
                        sim.paused = not sim.paused
                        print("Paused" if sim.paused else "Running", flush=True)
                    elif key == ord("R"):
                        if trial:
                            trial.reset()
                            sequence = trial.run()
                        else:
                            sim.reset()
                            robot.stop()
                        print("Reset and paused", flush=True)
                    elif key == ord("X"):
                        robot.stop()
                        sequence = None
                        print("Holding current position", flush=True)
                    elif not trial:
                        try:
                            manual_command(robot, key)
                        except ValueError as exc:
                            print("Rejected", exc, flush=True)
                for _ in range(16):
                    if sim.paused:
                        break
                    if sequence is None:
                        robot.update()
                        sim.step()
                        if robot.error:
                            print(robot.error, flush=True)
                            sim.paused = True
                            break
                    else:
                        phase = trial.phase
                        try:
                            next(sequence)
                            if phase != trial.phase:
                                print(trial.phase, flush=True)
                        except StopIteration:
                            print(f"Verified. Error {trial.error_mm:.2f} mm. R to reset.", flush=True)
                            sequence = None
                        except (RuntimeError, ValueError) as exc:
                            robot.stop()
                            print(f"Stopped during {trial.phase}. {exc}. R to reset.", flush=True)
                            sequence = None
            viewer.sync()
            deadline = max(deadline + 16 * sim.model.opt.timestep, perf_counter())
            sleep(max(0, deadline - perf_counter()))


if __name__ == "__main__":
    main()
