"""Two calibrated RGB views of the existing physics-based editor scene."""
import mujoco
import numpy as np

from perception.camera import Camera, Frame, HEIGHT, VERTICAL_FOV, WIDTH
from simulation.brick import numbers
from simulation.editor import Editor, make_model
from simulation.target import extract, plate_frame

CAMERAS = {
    "overhead": ((0, 0, .145), (0, 0, 0)),
    "oblique": ((.105, -.125, .105), (0, 0, .012)),
}
THIRD_VIEW = "opposite"


def camera_spec(name, position, look_at):
    backward = np.asarray(position) - look_at
    backward /= np.linalg.norm(backward)
    right = np.cross([0, 1, 0], backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    return dict(name=name, pos=numbers(position), xyaxes=numbers([*right, *up]),
                fovy=str(VERTICAL_FOV))


def camera_editor(*, third=False):
    return Editor(make_model(cameras=camera_specs(third=third)))


def camera_specs(origin=(0., 0., 0.), *, third=False):
    origin = np.asarray(origin)
    views = {**CAMERAS, THIRD_VIEW: ((-.105, .125, .105), (0, 0, .012))} if third else CAMERAS
    return [camera_spec(name, origin + position, origin + look_at)
            for name, (position, look_at) in views.items()]


def settled_scene(placements, *, third=False):
    editor = camera_editor(third=third)
    for x, y, turn in placements:
        editor.add()
        editor.move(x, y, turn)
        editor.release()
    return editor, extract(editor, require_connections=True).target


def capture(editor):
    """Read fixed camera calibration and render RGB without exposing scene data."""
    frames, _ = _capture(editor, labels=False)
    return frames


def capture_simulation(sim, *, names=CAMERAS):
    """Capture the RGB interface on another calibrated MuJoCo scene."""
    frames, _ = _capture(sim, labels=False, names=names)
    return frames


def robot_occlusions(sim, names):
    """Render a robot-only silhouette using link geometry and joint state."""
    model, data = sim.model, sim.data
    groups = model.geom_group.copy()
    root = model.body("base").id
    visible_robot = ((model.body_rootid[model.geom_bodyid] == root)
                     & (groups != 3) & (model.geom_rgba[:, 3] > 0))
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[0] = 1
    options.sitegroup[:] = 0
    try:
        model.geom_group[:] = np.where(visible_robot, 0, 5)
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            renderer.enable_segmentation_rendering()
            return {name: _robot_mask(renderer, data, name, options) for name in names}
    finally:
        model.geom_group[:] = groups


def _robot_mask(renderer, data, name, options):
    renderer.update_scene(data, camera=name, scene_option=options)
    return renderer.render()[..., 1] == mujoco.mjtObj.mjOBJ_GEOM


def capture_labels(editor, *, names=CAMERAS):
    """Training-only render passes from the same settled state as RGB."""
    return _capture(editor, labels=True, names=names)


def _capture(editor, *, labels, names=CAMERAS):
    model, data = editor.model, editor.data
    plate = plate_frame(data)
    inverse_rotation = plate[:3, :3].T
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    frames = []
    labels_by_view = []
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for name in names:
            index = model.camera(name).id
            focal = HEIGHT / (2 * np.tan(np.deg2rad(model.cam_fovy[index] / 2)))
            center = inverse_rotation @ (data.cam_xpos[index] - plate[:3, 3])
            # MuJoCo cameras are X right, Y up, looking along local -Z.
            axes = inverse_rotation @ data.cam_xmat[index].reshape(3, 3)
            axes = axes @ np.diag([1, -1, -1])
            camera = Camera(name, WIDTH, HEIGHT, focal, center, axes)
            renderer.update_scene(data, camera=name, scene_option=options)
            frames.append(Frame(camera, renderer.render().copy(), float(data.time)))
            if labels:
                renderer.enable_depth_rendering()
                depth = renderer.render()
                renderer.enable_segmentation_rendering()
                segmentation = renderer.render()
                renderer.disable_segmentation_rendering()
                labels_by_view.append((depth, segmentation))
    return tuple(frames), tuple(labels_by_view)
