"""Free-body bench for isolating brick contact from arm positioning errors."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from simulation.brick import HEIGHT, add_brick
from simulation.connections import Connections, add_welds


class Bench:
    def __init__(self, offset=0., yaw=0., timestep=.0005):
        root = ET.fromstring("""<mujoco model="Brick contact lab">
          <option integrator="implicitfast" cone="elliptic" impratio="5"/>
          <visual><map znear=".005"/><headlight ambient=".4 .4 .4"/></visual>
          <statistic extent=".12" center="0 0 .01"/>
          <worldbody>
            <light pos=".02 -.04 .15" dir="0 0 -1"/>
            <geom name="table" type="plane" size=".2 .2 .01" rgba=".18 .24 .3 1"/>
          </worldbody>
        </mujoco>""")
        root.find("option").set("timestep", str(timestep))
        world = root.find("worldbody")
        add_brick(world, "lower", (0, 0, .00001))
        add_brick(world, "upper", (offset, 0, HEIGHT+.004), yaw)
        self.names = ("lower", "upper")
        add_welds(root, self.names)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.connections = Connections(self.model, self.names)

    def step(self, upper=0., lower=0., centred=False):
        top, base = self.data.body("upper"), self.data.body("lower")
        midpoint = (top.xipos + base.xipos)/2
        for body, force in ((top, upper), (base, lower)):
            body.xfrc_applied[:] = 0
            body.xfrc_applied[2] = force
            if centred and force:
                # Apply vertical loads along the shared centreline. An offset
                # stack otherwise rolls over when lifted at the top body's COM.
                arm = midpoint - body.xipos
                body.xfrc_applied[3:5] = (arm[1]*force, -arm[0]*force)
        mujoco.mj_step(self.model, self.data)
        self.connections.update(self.data)


class Experiment:
    """Short, bounded force pulses in slow motion. Keys 6–9 avoid viewer shortcuts."""
    def __init__(self):
        self.bench = Bench()
        self.reset(0)

    def reset(self, case):
        self.case = case
        self.label, offset, yaw = [
            ("Aligned", 0., 0.), ("Misaligned 3 mm", .003, 0.),
            ("Crossed 90 deg", 0., np.pi/2), ("Offset one stud", .008, 0.)
        ][case]
        bench = self.bench
        # Editing the initial configuration is confined to a scene reset.
        bench.model.qpos0[7] = offset
        bench.model.qpos0[10:14] = (np.cos(yaw/2), 0, 0, np.sin(yaw/2))
        bench.reset()
        self.until = 0.
        self.action = "Settling"
        self.forces = (0., 0.)

    def command(self, key):
        if key == ord("9"):
            self.reset((self.case+1) % 4)
            return
        if key == ord("0"):
            self.reset(self.case)
            return
        joined = bool(self.bench.connections.held)
        pulses = {
            ord("6"): ("Press", .06, -.18, 0.),
            ord("7"): ("Lift", .07, .06 if joined else .032, 0.),
            ord("8"): ("Pull apart", .006, .38, -.45),
        }
        if key not in pulses or (key == ord("8") and not joined):
            return
        self.action, duration, top, bottom = pulses[key]
        self.until = self.bench.data.time + duration
        self.forces = top, bottom

    def tick(self):
        if self.bench.data.time >= self.until:
            self.forces = (0., 0.)
            self.action = "Free motion"
        self.bench.step(*self.forces, centred=self.action == "Pull apart" or
                        (self.action == "Lift" and bool(self.bench.connections.held)))

    def status(self):
        count = sum(self.bench.connections.held.values())
        state = f"Joined ({count} studs)" if count else "Unconnected"
        return f"{self.label}   |   {state}   |   {self.action}"


def run_lab():
    from queue import SimpleQueue
    from time import perf_counter, sleep

    import mujoco.viewer

    experiment = Experiment()
    bench = experiment.bench
    keys = SimpleQueue()
    help_text = "6 Press   7 Lift   8 Pull apart   9 Next case   0 Reset"
    print(help_text, flush=True)
    with mujoco.viewer.launch_passive(bench.model, bench.data, key_callback=keys.put,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, .014]
            viewer.cam.distance = .082
            viewer.cam.azimuth = 115
            viewer.cam.elevation = -27
            viewer.opt.geomgroup[3] = 0
        while viewer.is_running():
            start = perf_counter()
            with viewer.lock():
                while not keys.empty():
                    key = keys.get()
                    if key == ord("0"):
                        viewer.opt.geomgroup[0] = 1
                    experiment.command(key)
                # Four 0.5 ms steps per frame, about 1/8 speed at 60 fps.
                for _ in range(4):
                    experiment.tick()
            viewer.set_texts((None, None, experiment.status()+"\n"+help_text, ""))
            viewer.sync()
            sleep(max(0, 1/60 - (perf_counter()-start)))
