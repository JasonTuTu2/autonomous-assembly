from queue import SimpleQueue
from time import perf_counter, sleep

import mujoco.viewer

from simulation.environment import Simulation


def main():
    sim = Simulation()
    keys = SimpleQueue()
    print("Paused. P: run/pause   R: reset and pause   G: toggle jaw", flush=True)
    with mujoco.viewer.launch_passive(
        sim.model, sim.data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0.18, 0, 0.15]
            viewer.cam.distance = 0.87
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
                        sim.reset()
                        print("Reset and paused", flush=True)
                    elif key == ord("G"):
                        jaw = sim.data.actuator("gripper").ctrl
                        jaw[0] = 0.0 if jaw[0] > 0 else 0.6
                # Advance 16 ms per frame, independent of rendering time.
                for _ in range(16):
                    sim.step()
            viewer.sync()
            deadline = max(deadline + 16 * sim.model.opt.timestep, perf_counter())
            sleep(max(0, deadline - perf_counter()))


if __name__ == "__main__":
    main()
