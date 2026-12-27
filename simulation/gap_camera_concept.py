"""Open a paused preview of a gripper-mounted camera looking across the stud gap."""
from time import sleep
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from perception.camera import WRIST_CAMERA_ROLE
from robotics.assembly import DEST, PICK, scene
from robotics.grasp import GRIPS
from robotics.kinematics import Kinematics
from simulation.brick import HEIGHT, numbers
from simulation.cameras import camera_spec, camera_specs, capture_simulation
from simulation.environment import Simulation
from simulation.replica_viewer import ReplicaViewer

GAP = .004
LENS = [-.069, .038, -.097]
HIGHER_LENS = [-.069, .038, -.078]
GAP_TARGET = [.004, 0., -PICK-GAP/2]
GAP_CAMERA = WRIST_CAMERA_ROLE
SIDE_LENSES = {
    "gripper-face-side": (-.077, 0., -.091),
    "gripper-face-end": (.004, .081, -.091),
}


def draw_mount(gripper, lens=LENS):
    """Show the bracket and camera housing without adding contact geometry."""
    attributes = dict(contype="0", conaffinity="0", mass="0", group="2")
    housing = np.array(lens) + [-.007, .002, .001]
    elbow = housing.copy()
    elbow[2] = -.060
    for index, endpoints in enumerate(([-.012, .007, -.025, *elbow], [*elbow, *housing])):
        ET.SubElement(gripper, "geom", name=f"gap_mount_bar{index}", type="capsule",
                      fromto=numbers(endpoints), size=".0026",
                      rgba="1 .52 .08 1", **attributes)
    ET.SubElement(gripper, "geom", name="gap_mount_housing", type="box", pos=numbers(housing),
                  size=".005 .007 .005", rgba=".12 .55 .73 1", **attributes)


def gap_camera_spec(lens=LENS, *, name=GAP_CAMERA):
    camera = dict(camera_spec(name, lens, GAP_TARGET), mount="gripper", fovy="42")
    backward = np.asarray(lens)-GAP_TARGET
    backward /= np.linalg.norm(backward)
    right = np.cross([0, 0, 1], backward)
    right /= np.linalg.norm(right)
    camera["xyaxes"] = numbers([*right, *np.cross(backward, right)])
    return camera


def wrist_face_camera_specs():
    return tuple(gap_camera_spec(lens, name=name) for name, lens in SIDE_LENSES.items())


def concept_scene(*, lens=LENS, yaw=90):
    origin = np.r_[DEST, HEIGHT]
    camera = gap_camera_spec(lens)
    sim = Simulation(scene(("part0", "part1"), cameras=[*camera_specs(origin), camera],
                           gripper_decoration=lambda gripper: draw_mount(gripper, lens)))
    place_preview(sim, GAP, yaw)
    model = sim.model
    for index, color in enumerate(((.08, .38, .85), (.92, .24, .10))):
        body = model.body(f"part{index}").id
        visible = (model.geom_bodyid == body) & (model.geom_group == 2)
        model.geom_rgba[visible, :3] = color
    return sim


def place_preview(sim, gap, yaw):
    grip = GRIPS["width"]
    roll = grip.target_roll(yaw)
    wrist = np.r_[DEST-grip.offset*grip.direction(roll), PICK+2*HEIGHT+gap]
    kinematics = Kinematics(sim.model)
    sim.data.qpos[:5] = kinematics.vertical(wrist, sim.data.qpos[:5].copy(), roll)
    sim.data.joint("gripper").qpos[:] = grip.closed
    sim.data.joint("part0").qpos[:] = [*DEST, HEIGHT, 1., 0., 0., 0.]
    half_angle = np.deg2rad(yaw)/2
    sim.data.joint("part1").qpos[:] = [*DEST, 2*HEIGHT+gap,
                                      np.cos(half_angle), 0., 0., np.sin(half_angle)]
    mujoco.mj_forward(sim.model, sim.data)


def main():
    sim = concept_scene()
    names = (GAP_CAMERA, "oblique", "overhead")
    frames = capture_simulation(sim, names=names)
    trial = SimpleNamespace(sim=sim, completed=1, names=("part0", "part1"),
                            phase="paused concept", peak_press=0.)
    with ReplicaViewer(trial, names, names) as preview:
        preview.publish(frames)
        preview.show("Orange bracket and blue camera housing | Red brick is 4 mm above seating")
        print("Opened the gripper-side camera concept. Close its window to exit.", flush=True)
        while preview.is_running():
            sleep(.1)


if __name__ == "__main__":
    main()
