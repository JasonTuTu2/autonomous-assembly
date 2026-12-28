"""Display the MuJoCo workcell and live controller camera frames together."""
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from simulation.cameras import FOUR_CAMERA_OVERVIEW, OVERHEAD_BACKUPS, camera_mount_ids, draw_camera_mounts
from simulation.target import plate_frame

FEED_WIDTH, FEED_HEIGHT = 320, 240
AUTO_OVERHEAD = "overhead (auto)"
FIXED_OVERHEAD = "overhead (fixed)"
REQUIRED_COVERAGE = .75


class ViewerClosed(Exception):
    """The operator closed the viewer while a simulated build was running."""


class OverheadView:
    """Choose the live camera with the clearest view of the plate around the arm."""
    def __init__(self, model, names):
        cameras = ("overhead", *OVERHEAD_BACKUPS, "oblique", "replica-alt", "replica-low")
        self.cameras = {name: model.camera(name).id for name in cameras if name in names}
        root = model.body("base").id
        groups = model.geom_group
        visible = np.isin(groups, (0, 1, 2)) & (model.geom_rgba[:, 3] > 0)
        self.robot_groups = np.where(visible & (model.body_rootid[model.geom_bodyid] == root), 0, 5)
        self.group_mask = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        x, y = np.meshgrid(np.linspace(-.028, .028, 9), np.linspace(-.028, .028, 9))
        self.samples = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        # Give the centre extra weight without ignoring bricks near the edges.
        self.weights = np.where(np.max(np.abs(self.samples[:, :2]), axis=1) <= .014, 2., 1.)
        self.geoms = np.empty(x.size, dtype=np.int32)
        self.depth = np.empty(x.size)

    def choose(self, model, data):
        plate = plate_frame(data)
        points = self.samples @ plate[:3, :3].T + plate[:3, 3]
        original_groups = model.geom_group.copy()
        model.geom_group[:] = self.robot_groups
        try:
            coverage = {}
            for name, camera in self.cameras.items():
                eye = data.cam_xpos[camera]
                rays = points-eye
                distance = np.linalg.norm(rays, axis=1)
                directions = (rays/distance[:, None]).ravel()
                mujoco.mj_multiRay(model, data, eye, directions, self.group_mask, True, -1,
                                   self.geoms, self.depth, None, len(points), float(distance.max()))
                visible = (self.depth < 0) | (self.depth >= distance)
                fraction = float(np.average(visible, weights=self.weights))
                if fraction >= REQUIRED_COVERAGE and name == "overhead":
                    return name, fraction
                coverage[name] = fraction
            # Prefer a top angle when it still covers most of the build.
            top_views = {name: coverage[name] for name in OVERHEAD_BACKUPS if name in coverage}
            if top_views and max(top_views.values()) >= REQUIRED_COVERAGE:
                coverage = top_views
            best = max(coverage, key=coverage.get)
            return best, coverage[best]
        finally:
            model.geom_group[:] = original_groups


def fitted_size(width, height, available_width, available_height):
    scale = min(available_width / width, available_height / height)
    return max(1, int(width*scale)), max(1, int(height*scale))


def display(path, poses, label, names, primary, feeds, ready, stop, resume, restock):
    import tkinter as tk
    from tkinter import ttk

    try:
        from cv2 import INTER_AREA, INTER_LINEAR, resize
    except ImportError:
        def resize(rgb, size, *, interpolation):
            width, height = size
            rows = np.arange(height)*rgb.shape[0]//height
            cols = np.arange(width)*rgb.shape[1]//width
            return rgb[rows[:, None], cols]

        INTER_AREA = INTER_LINEAR = None

    model = mujoco.MjModel.from_binary_path(path)
    data = mujoco.MjData(model)
    mounts = camera_mount_ids(model)
    camera = mujoco.MjvCamera()
    lookat, overview = (FOUR_CAMERA_OVERVIEW if len(mounts) == 4 else ((.19, -.01, .08), (.62, 105., -36.)))
    camera.lookat[:] = lookat
    camera.distance, camera.azimuth, camera.elevation = overview
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    smart_overhead = (OverheadView(model, names)
                      if "overhead" in names and any(name in names for name in OVERHEAD_BACKUPS)
                      else None)
    choices = ((AUTO_OVERHEAD, *(FIXED_OVERHEAD if name == "overhead" else name for name in names))
               if smart_overhead is not None else names)

    root = tk.Tk()
    root.title("MuJoCo Camera-Guided Assembly")
    root.geometry(f"{min(1050, root.winfo_screenwidth()-60)}x"
                  f"{min(830, root.winfo_screenheight()-100)}")
    root.columnconfigure(0, weight=2, uniform="views")
    root.columnconfigure(1, weight=1, uniform="views")
    root.rowconfigure(1, weight=1)
    status = ttk.Label(root, padding=(12, 8))
    status.grid(row=0, column=0, columnspan=2, sticky="ew")
    def viewport(parent):
        widget = tk.Canvas(parent, width=1, height=1, bg="#15191e", highlightthickness=0)
        widget.image_item = widget.create_image(0, 0)
        return widget

    workcell = viewport(root)
    workcell.grid(row=1, column=0, sticky="nsew", padx=(8, 6), pady=(0, 8))
    camera_panel = ttk.Frame(root)
    camera_panel.grid(row=1, column=1, sticky="nsew", padx=(0, 8), pady=(0, 8))
    camera_panel.columnconfigure(0, weight=1)
    panels = []
    for i, name in enumerate(primary[:3]):
        selected = tk.StringVar(value=AUTO_OVERHEAD if name == "overhead" and smart_overhead else name)
        ttk.Combobox(camera_panel, textvariable=selected, values=choices,
                     state="readonly").grid(row=2*i, column=0, sticky="ew")
        image = viewport(camera_panel)
        image.caption = image.create_text(8, 8, anchor="nw", fill="white",
                                          font=("TkDefaultFont", 10, "bold"))
        image.grid(row=2*i+1, column=0, sticky="nsew", pady=(0, 4))
        camera_panel.rowconfigure(2*i+1, weight=1, uniform="feeds")
        panels.append((selected, image))

    drag = None

    def start_drag(event):
        nonlocal drag
        drag = event.x, event.y

    def move(event, action):
        nonlocal drag
        if drag is not None:
            scale = max(1, workcell.winfo_height())
            mujoco.mjv_moveCamera(model, action, (event.x-drag[0])/scale,
                                 (event.y-drag[1])/scale, camera)
            drag = event.x, event.y

    def zoom(steps):
        camera.distance = float(np.clip(camera.distance * .88**steps, .05, 4.))

    workcell.bind("<ButtonPress-1>", start_drag)
    workcell.bind("<ButtonPress-3>", start_drag)
    workcell.bind("<B1-Motion>", lambda event: move(event, mujoco.mjtMouse.mjMOUSE_ROTATE_V))
    workcell.bind("<B3-Motion>", lambda event: move(event, mujoco.mjtMouse.mjMOUSE_MOVE_V))
    workcell.bind("<MouseWheel>", lambda event: zoom(event.delta/120))
    workcell.bind("<Button-4>", lambda _event: zoom(1))
    workcell.bind("<Button-5>", lambda _event: zoom(-1))
    root.bind("<F11>", lambda _event: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
    root.bind("<Escape>", lambda _event: root.attributes("-fullscreen", False))
    root.bind("<KeyPress-p>", lambda _event: resume.set())
    root.bind("<KeyPress-s>", lambda _event: restock.set())

    def set_image(widget, rgb):
        original_height, original_width = rgb.shape[:2]
        available = widget.winfo_width(), widget.winfo_height()
        width, height = fitted_size(original_width, original_height, *available)
        if (width, height) != (original_width, original_height):
            rgb = resize(rgb, (width, height), interpolation=INTER_AREA
                         if width < original_width else INTER_LINEAR)
        ppm = f"P6\n{width} {height}\n255\n".encode("ascii") + rgb.tobytes()
        widget.photo = tk.PhotoImage(data=ppm, format="PPM")
        widget.coords(widget.image_item, available[0]/2, available[1]/2)
        widget.itemconfigure(widget.image_item, image=widget.photo)

    with mujoco.Renderer(model, width=640, height=480) as renderer:
        def refresh():
            if stop.is_set():
                root.destroy()
                return
            data.qpos[:] = poses[:]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=options)
            draw_camera_mounts(renderer.scene, model, data, mounts)
            set_image(workcell, renderer.render())
            status.configure(text=label.value.decode("utf-8", errors="replace"))
            requested = [choice.get() for choice, _ in panels]
            chosen = smart_overhead.choose(model, data) if AUTO_OVERHEAD in requested else None
            aliases = {FIXED_OVERHEAD: "overhead"}
            if chosen:
                aliases[AUTO_OVERHEAD] = chosen[0]
            sources = [aliases.get(name, name) for name in requested]
            direct = {name for name in requested if name in OVERHEAD_BACKUPS}
            if chosen:
                direct.add(chosen[0])
            rendered = {}
            for name in direct:
                renderer.update_scene(data, camera=name, scene_option=options)
                rendered[name] = renderer.render()
            with feeds.get_lock():
                snapshots = np.frombuffer(feeds.get_obj(), dtype=np.uint8).reshape(
                    len(names), FEED_HEIGHT, FEED_WIDTH, 3)
                selected = [rendered[source] if source in rendered else snapshots[names.index(source)].copy()
                            for source in sources]
            for name, (_, panel), rgb in zip(requested, panels, selected, strict=True):
                set_image(panel, rgb)
                caption = ""
                if name == AUTO_OVERHEAD and chosen[0] != "overhead":
                    caption = f"Live alternate · {chosen[0]}"
                    if chosen[1] < REQUIRED_COVERAGE:
                        caption += " · plate partly blocked"
                panel.itemconfigure(panel.caption, text=caption)
            ready.set()
            root.after(45, refresh)

        refresh()
        root.mainloop()


class ReplicaViewer:
    def __init__(self, trial, names, primary):
        self.trial = trial
        self.names = tuple(names)
        self.primary = tuple(primary)
        context = get_context("spawn")
        self.poses = context.Array("d", trial.sim.data.qpos.tolist())
        self.label = context.Array("c", 512)
        self.feeds = context.Array("B", len(names)*FEED_HEIGHT*FEED_WIDTH*3)
        self.ready, self.stop = context.Event(), context.Event()
        self.resume, self.restock = context.Event(), context.Event()
        self.context = context

    def __enter__(self):
        self.directory = TemporaryDirectory(prefix="replica-viewer-")
        snapshot = str(Path(self.directory.name)/"scene.mjb")
        mujoco.mj_saveModel(self.trial.sim.model, snapshot)
        self.process = self.context.Process(
            target=display, args=(snapshot, self.poses, self.label, self.names, self.primary,
                                  self.feeds, self.ready, self.stop, self.resume, self.restock), daemon=True)
        self.process.start()
        if not self.ready.wait(15):
            self.__exit__()
            raise OSError("MuJoCo camera viewer did not open")
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.process.join(4)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.directory.cleanup()

    def is_running(self):
        if self.process.is_alive():
            return True
        if self.process.exitcode:
            raise OSError(f"MuJoCo camera viewer exited with code {self.process.exitcode}")
        return False

    def publish(self, frames):
        with self.feeds.get_lock():
            target = np.frombuffer(self.feeds.get_obj(), dtype=np.uint8).reshape(
                len(self.names), FEED_HEIGHT, FEED_WIDTH, 3)
            for frame in frames:
                target[self.names.index(frame.camera.name)] = frame.rgb[::2, ::2]

    def show(self, notice=""):
        trial = self.trial
        self.poses[:] = trial.sim.data.qpos
        status = (f"{trial.completed}/{len(trial.names)} bricks | {trial.phase}"
                  f" | {trial.peak_press:.2f} N peak\n{notice}")
        self.label.value = status.encode("utf-8")[:511]

    def recovery_pause(self, fault):
        self.resume.clear()
        self.restock.clear()
        notice = f"P Recheck and resume · S Move brick to stock\n{fault}"
        while self.is_running():
            if self.restock.is_set():
                self.restock.clear()
                changed = self.trial.operator_restock()
                notice = ("Brick at stock. Press P for fresh checks." if changed
                          else "Brick cannot be moved safely. Press P to recheck.")
            self.show(notice)
            if self.resume.wait(.05):
                return True
        raise ViewerClosed()
