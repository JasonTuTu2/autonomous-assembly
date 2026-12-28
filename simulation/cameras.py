"""Two calibrated RGB views of the existing physics-based editor scene."""
from time import perf_counter

import mujoco
import numpy as np

from perception.camera import Camera, Frame, FIXED_CAMERA_ROLES, HEIGHT, VERTICAL_FOV, WIDTH, WRIST_CAMERA_ROLE
from perception.stream import FrameStream
from simulation.brick import numbers
from simulation.editor import Editor, make_model
from simulation.target import extract, plate_frame

CAMERAS = {
    "overhead": ((0, 0, .145), (0, 0, 0)),
    "oblique": ((.105, -.125, .105), (0, 0, .012)),
}
WORKCELL_VIEWS = FIXED_CAMERA_ROLES
THIRD_VIEW = WORKCELL_VIEWS[-1]
WORKCELL_CAPTURE_RESOLUTION = (960, 720)
FOUR_CAMERA_OVERVIEW = ((.19, 0., .105), (.67, 130., -50.))
WORKCELL_AIM = (0., .076, .012)
# The same mounts cover the plate and supply tray in both editor and replica.
WORKCELL_CAMERAS = {
    "overhead": ((0., .076, .280), (0., .076, 0.)),
    "oblique": ((.145, -.046, .153), WORKCELL_AIM),
    "opposite": ((-.154, .182, .147), WORKCELL_AIM),
}
OVERHEAD_BACKUPS = {
    "overhead-high-front": (.115, -.082, .245),
    "overhead-high-rear": (-.125, .095, .235),
}


def camera_spec(name, position, look_at):
    backward = np.asarray(position) - look_at
    backward /= np.linalg.norm(backward)
    right = np.cross([0, 1, 0], backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    return dict(name=name, pos=numbers(position), xyaxes=numbers([*right, *up]),
                fovy=str(VERTICAL_FOV))


def camera_editor(*, third=False, shared_workcell=False):
    return Editor(make_model(cameras=camera_specs(third=third, shared_workcell=shared_workcell)))


def camera_specs(origin=(0., 0., 0.), *, third=False, shared_workcell=False):
    origin = np.asarray(origin)
    if shared_workcell:
        return [dict(camera_spec(name, origin + position, origin + look_at),
                     fovy="54" if name == "overhead" else "58")
                for name, (position, look_at) in WORKCELL_CAMERAS.items()]
    views = {**CAMERAS, THIRD_VIEW: ((-.105, .125, .105), (0, 0, .012))} if third else CAMERAS
    return [camera_spec(name, origin + position, origin + look_at)
            for name, (position, look_at) in views.items()]


def overhead_backup_specs(origin):
    """Elevated views looking across the plate from opposite sides."""
    return [dict(camera_spec(name, origin+offset, origin+[0., 0., .016]), fovy="36")
            for name, offset in OVERHEAD_BACKUPS.items()]


def camera_mount_ids(model):
    roles = (*FIXED_CAMERA_ROLES, WRIST_CAMERA_ROLE)
    return tuple(index for index in range(model.ncam) if model.camera(index).name in roles)


def draw_camera_mounts(scene, model, data, camera_ids):
    """Add camera housings to the overview scene, outside the physics model."""
    for index in camera_ids:
        if scene.maxgeom - scene.ngeom < 2:
            break
        lens = data.cam_xpos[index]
        axes = data.cam_xmat[index].reshape(3, 3)
        wrist = model.camera(index).name == WRIST_CAMERA_ROLE
        scale = .65 if wrist else 1.
        housing_color = (.99, .39, .22, 1.) if wrist else (.99, .70, .18, 1.)
        for shape, size, position, color in (
                (mujoco.mjtGeom.mjGEOM_BOX, (.010, .007, .004), lens + .004*scale*axes[:, 2], housing_color),
                (mujoco.mjtGeom.mjGEOM_CYLINDER, (.004, .002, 0.), lens, (.085, .12, .16, 1.))):
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], shape, np.asarray(size)*scale, position,
                               axes.ravel(), np.asarray(color, dtype=np.float32))
            scene.ngeom += 1


def settled_scene(placements, *, third=False, shared_workcell=False):
    editor = camera_editor(third=third, shared_workcell=shared_workcell)
    for x, y, turn in placements:
        editor.add()
        editor.move(x, y, turn)
        editor.release()
    return editor, extract(editor, require_connections=True).target


def capture(editor, *, names=CAMERAS):
    """Read fixed camera calibration and render RGB without exposing scene data."""
    frames, _ = _capture(editor, labels=False, names=names)
    return frames


def capture_simulation(sim, *, names=CAMERAS):
    """Capture the RGB interface on another calibrated MuJoCo scene."""
    frames, _ = _capture(sim, labels=False, names=names)
    return frames


def robot_occlusions(sim, names, *, resolution=(WIDTH, HEIGHT)):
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
        with sized_renderer(model, *resolution) as renderer:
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


class SimulationCameraStream:
    """Sample fixed views on the simulation owner thread with one render context."""

    def __init__(self, scene, *, names=CAMERAS, period=.1, resolution=(WIDTH, HEIGHT)):
        self.scene = scene
        self.frames = FrameStream(names)
        self.period = period
        self.width, self.height = resolution
        self.last_s = None
        self.capture_sets = 0
        self.render_time_s = 0.
        self._capture_s = None
        self._captured = {}

    def __enter__(self):
        self.renderer = sized_renderer(self.scene.model, self.width, self.height)
        return self

    def __exit__(self, *exc):
        self.renderer.close()

    def tick(self, now_s, *, force=False):
        if self.last_s is not None:
            if now_s < self.last_s:
                self.frames.reset()
            elif now_s == self.last_s or (not force and now_s-self.last_s < self.period):
                return
        frames = self._capture(now_s, self.frames.names)
        self.frames.publish(frames, now_s=now_s)
        self.last_s = now_s
        self.capture_sets += 1

    def checkpoint(self, now_s, names):
        """Render only the requested views and restart the periodic sampling interval."""
        if self.last_s is not None and now_s < self.last_s:
            self.frames.reset()
        self.last_s = now_s
        return self._capture(now_s, names)

    def _capture(self, now_s, names):
        if now_s != self._capture_s:
            self._capture_s = now_s
            self._captured.clear()
        missing = tuple(name for name in names if name not in self._captured)
        if missing:
            start = perf_counter()
            frames, _ = _render(self.scene, self.renderer, labels=False,
                                names=missing, timestamp=now_s)
            self._captured.update((frame.camera.name, frame) for frame in frames)
            self.render_time_s += perf_counter()-start
        return tuple(self._captured[name] for name in names)

    def read(self, now_s, names=None):
        return self.frames.read(now_s=now_s, names=names)


def sized_renderer(model, width, height):
    visual = model.vis.global_
    original = visual.offwidth, visual.offheight
    try:
        visual.offwidth = max(original[0], width)
        visual.offheight = max(original[1], height)
        return mujoco.Renderer(model, height=height, width=width)
    finally:
        visual.offwidth, visual.offheight = original


def _capture(editor, *, labels, names=CAMERAS):
    with mujoco.Renderer(editor.model, height=HEIGHT, width=WIDTH) as renderer:
        return _render(editor, renderer, labels=labels, names=names,
                       timestamp=float(editor.data.time))


def _render(editor, renderer, *, labels, names, timestamp):
    model, data = editor.model, editor.data
    plate = plate_frame(data)
    inverse_rotation = plate[:3, :3].T
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    frames = []
    labels_by_view = []
    for name in names:
        index = model.camera(name).id
        focal = renderer.height / (2 * np.tan(np.deg2rad(model.cam_fovy[index] / 2)))
        center = inverse_rotation @ (data.cam_xpos[index] - plate[:3, 3])
        # MuJoCo cameras are X right, Y up, looking along local -Z.
        axes = inverse_rotation @ data.cam_xmat[index].reshape(3, 3)
        axes = axes @ np.diag([1, -1, -1])
        camera = Camera(name, renderer.width, renderer.height, focal, center, axes)
        renderer.update_scene(data, camera=name, scene_option=options)
        frames.append(Frame(camera, renderer.render(), timestamp))
        if labels:
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render()
            renderer.disable_segmentation_rendering()
            labels_by_view.append((depth, segmentation))
    return tuple(frames), tuple(labels_by_view)
