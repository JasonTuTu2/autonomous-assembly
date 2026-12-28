"""One window for the design, scan result, and simulated robot workcell."""
from copy import copy
from time import monotonic, sleep
import tkinter as tk
from tkinter import ttk

from cv2 import INTER_AREA, INTER_LINEAR, addWeighted, imread, resize
import glfw
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from planning.structure import Brick
from robotics.recovery import Fault, Issue
from simulation.cameras import (FOUR_CAMERA_OVERVIEW, OVERHEAD_BACKUPS, camera_mount_ids, draw_camera_mounts,
                                sized_renderer)
from simulation.editor import command
from simulation.replica_viewer import AUTO_OVERHEAD, FIXED_OVERHEAD, OverheadView, ViewerClosed, fitted_size
from simulation.target import plate_frame


ZOOM_TIME = .86
BRICK_TIME = .56
WORKCELL_LOOKAT = np.array([.17, -.005, .075])
WORKCELL_CAMERA = (.59, 105., -39.)
WORKCELL_RESOLUTION = (800, 600)
PREVIEW_RESOLUTION = (400, 300)
DRAW_PERIOD = 1/30
OVERHEAD_PERIOD = .15
WORKCELL_FLOOR_BRIGHTNESS = .8
ARM_BLUE = (.40, .70, .92)
SERVO_BLACK = (.042, .046, .054)


def workcell_display_model(model, editor_model):
    """Copy the model before applying presentation colors."""
    display = copy(model)
    floor = display.geom("table")
    floor.rgba[:] = editor_model.geom("floor").rgba
    # The brighter workcell lighting raises the rendered floor RGB.
    floor.rgba[:3] *= WORKCELL_FLOOR_BRIGHTNESS
    floor.matid[:] = -1

    plate = display.geom_bodyid == display.body("plate").id
    editor_plate = editor_model.geom_bodyid == editor_model.body("plate").id
    display.geom_rgba[plate] = editor_model.geom_rgba[editor_plate]
    display.geom_matid[plate] = -1

    root = display.body("base").id
    arm = ((display.body_rootid[display.geom_bodyid] == root)
           & (display.geom_group == 2) & (display.geom_type == mujoco.mjtGeom.mjGEOM_MESH))
    for geom in np.flatnonzero(arm):
        mesh = display.mesh(display.geom_dataid[geom]).name
        display.geom_rgba[geom, :3] = SERVO_BLACK if mesh.startswith("sts3215_") else ARM_BLUE
        display.geom_matid[geom] = -1
    return display


def ease(progress):
    t = np.clip(progress, 0., 1.)
    return t*t*(3.-2.*t)


class SupplyHandoff:
    """Animate the scanned target in a renderer copy, in reverse support order."""

    def __init__(self, trial, display_data):
        self.stock = trial.sim.data.qpos.copy()
        self.origin = plate_frame(trial.sim.data)
        self.bricks = []
        placements = reversed(tuple(zip(trial.names, trial.instructions, strict=True)))
        for name, row in sorted(placements, key=lambda item: item[1][2], reverse=True):
            address = trial.sim.model.joint(name).qposadr[0]
            goal = Brick(*row).world_pose(self.origin)
            rotation = Rotation.from_matrix(goal[:3, :3])
            stock_rotation = Rotation.from_quat(np.roll(self.stock[address+3:address+7], -1))
            blend = Slerp([0., 1.], Rotation.concatenate((rotation, stock_rotation)))
            self.bricks.append((address, goal[:3, 3], blend))
        self.data = display_data
        self.duration = ZOOM_TIME+BRICK_TIME*len(self.bricks)

    def apply(self, seconds):
        self.data.qpos[:] = self.stock
        if seconds >= self.duration:
            return
        for i, (address, start, rotation) in enumerate(self.bricks):
            u = np.clip((seconds-ZOOM_TIME-i*BRICK_TIME)/BRICK_TIME, 0., 1.)
            if u >= 1.:
                continue
            destination = self.stock[address:address+3]
            travel = ease((u-.22)/.56)
            position = start+(destination-start)*travel
            lift = ease(u/.22)*(1.-ease((u-.78)/.22))
            height = max(self.origin[2, 3]+.067, start[2]+.025)
            position[2] += (height-position[2])*lift
            self.data.qpos[address:address+3] = position
            self.data.qpos[address+3:address+7] = np.roll(rotation(travel).as_quat(), 1)


def viewport(parent):
    widget = tk.Canvas(parent, width=1, height=1, bg="#15191e", highlightthickness=0)
    widget.image_item = widget.create_image(0, 0)
    return widget


def set_image(widget, rgb):
    height, width = rgb.shape[:2]
    available = widget.winfo_width(), widget.winfo_height()
    output = fitted_size(width, height, *available)
    if output != (width, height):
        rgb = resize(rgb, output, interpolation=INTER_AREA if output[0] < width else INTER_LINEAR)
    width, height = output
    ppm = f"P6\n{width} {height}\n255\n".encode("ascii") + rgb.tobytes()
    widget.photo = tk.PhotoImage(master=widget, data=ppm, format="PPM")
    widget.coords(widget.image_item, available[0]/2, available[1]/2)
    widget.itemconfigure(widget.image_item, image=widget.photo)


class LiveWorkcell:
    def __init__(self, editor, scan_names):
        self.editor = editor
        self.scan_names = scan_names
        self.root = tk.Tk()
        self.root.title("Autonomous LEGO Assembly")
        self.root.geometry(f"{min(1120, self.root.winfo_screenwidth()-60)}x"
                           f"{min(800, self.root.winfo_screenheight()-100)}")
        self.root.minsize(640, 480)
        self.root.columnconfigure(0, weight=2, uniform="views")
        self.root.columnconfigure(1, weight=1, uniform="views")
        self.root.rowconfigure(1, weight=1)
        self.toolbar = ttk.Frame(self.root, padding=(8, 6))
        self.toolbar.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.scan_button = ttk.Button(self.toolbar, text="Scan design", command=self.request_scan)
        self.scan_button.pack(side="left")
        self.result_button = ttk.Button(self.toolbar, text="Scan result", command=self.show_scan_preview)
        self.result_button.pack(side="left", padx=(6, 0))
        self.pause_button = ttk.Button(self.toolbar, text="Pause build", command=self.toggle_pause)
        self.pause_button.pack(side="left", padx=(6, 0))
        self.restock_button = ttk.Button(self.toolbar, text="Move brick to stock", command=self.restock_brick)
        self.restock = None
        self.edit_button = ttk.Button(self.toolbar, text="Back to design", command=self.restore_editor)
        self.edit_button.pack(side="left", padx=(6, 0))
        self.stage = ttk.Label(self.toolbar, padding=(12, 0))
        self.stage.pack(side="left", fill="x", expand=True)

        self.workcell = viewport(self.root)
        self.workcell.grid(row=1, column=0, sticky="nsew", padx=(8, 6))
        side = ttk.Frame(self.root)
        side.grid(row=1, column=1, sticky="nsew", padx=(0, 8))
        side.columnconfigure(0, weight=1)
        self.panels = []
        for index in range(3):
            choice = tk.StringVar(master=self.root)
            menu = ttk.Combobox(side, textvariable=choice, state="readonly")
            menu.grid(row=2*index, column=0, sticky="ew")
            image = viewport(side)
            image.caption = image.create_text(7, 7, anchor="nw", fill="white")
            image.grid(row=2*index+1, column=0, sticky="nsew", pady=(0, 4))
            side.rowconfigure(2*index+1, weight=1, uniform="feeds")
            self.panels.append((choice, menu, image))
        self.status = ttk.Label(self.root, padding=(8, 5), wraplength=880)
        self.status.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.hint = ttk.Label(self.root, padding=(8, 0, 8, 5))
        self.hint.grid(row=3, column=0, columnspan=2, sticky="ew")

        self.renderer = None
        self.feed_renderer = None
        self.camera = mujoco.MjvCamera()
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = 0
        self.closed = False
        self.cancelled = False
        self.scan_requested = False
        self.mode = ""
        self.result_image = None
        self.result_window = None
        self.last_workcell_image = None
        self.transition_image = None
        self.transition_blend = 1.
        self.paused = False
        self.last_draw = 0.
        self.drag = None
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<KeyPress>", self.key)
        self.workcell.bind("<ButtonPress-1>", self.start_drag)
        self.workcell.bind("<ButtonPress-3>", self.start_drag)
        self.workcell.bind("<B1-Motion>", lambda event: self.move(event, mujoco.mjtMouse.mjMOUSE_ROTATE_V))
        self.workcell.bind("<B3-Motion>", lambda event: self.move(event, mujoco.mjtMouse.mjMOUSE_MOVE_V))
        self.workcell.bind("<MouseWheel>", self.zoom)
        self.restore_editor()
        self.set_result(None)

    def attach(self, model, data, names, primary):
        self.close_renderers()
        self.model, self.data = model, data
        self.camera_mounts = camera_mount_ids(model)
        self.renderer = sized_renderer(model, *WORKCELL_RESOLUTION)
        self.feed_renderer = sized_renderer(model, *PREVIEW_RESOLUTION)
        self.overhead = OverheadView(model, names) if any(name in OVERHEAD_BACKUPS for name in names) else None
        self.overhead_name = "overhead"
        self.next_overhead_check = 0.
        self.last_draw = 0.
        choices = ((AUTO_OVERHEAD, *(FIXED_OVERHEAD if name == "overhead" else name for name in names))
                   if self.overhead is not None else names)
        for i, (choice, menu, panel) in enumerate(self.panels):
            menu.configure(values=choices)
            if i < len(primary):
                name = primary[i]
                choice.set(AUTO_OVERHEAD if name == "overhead" and self.overhead is not None else name)
                menu.grid()
                panel.grid()
            else:
                choice.set("")
                menu.grid_remove()
                panel.grid_remove()

    def restore_editor(self):
        self.attach(self.editor.model, self.editor.data, self.scan_names, self.scan_names)
        self.camera.lookat[:] = [0, 0, .012]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = .15, 90, -54
        self.set_mode("Design")
        self.describe_editor()

    def set_mode(self, mode):
        self.mode = mode
        self.stage.configure(text=mode)
        self.scan_button.configure(state="normal" if mode == "Design" else "disabled")
        self.pause_button.configure(state="normal" if mode in ("Assembly", "Recovery paused") else "disabled",
                                    text="Recheck and resume" if mode == "Recovery paused" else "Pause build")
        if mode == "Recovery paused":
            self.restock_button.pack(side="left", padx=(6, 0), before=self.edit_button)
        else:
            self.restock_button.pack_forget()
        self.edit_button.configure(state="normal" if mode == "Build finished" else "disabled")
        self.hint.configure(text=(
            "6 Add  ·  Arrows Move  ·  7 Rotate  ·  Enter Place  ·  V Scan" if mode == "Design"
            else "P Recheck and resume  ·  S Move brick to stock  ·  X Cancel" if mode == "Recovery paused"
            else "P Pause / resume  ·  X Cancel  ·  F11 Fullscreen"))

    def describe_editor(self):
        self.status.configure(text=f"{len(self.editor.placed)}/5 bricks placed   {self.editor.message}")

    def request_scan(self):
        if self.mode == "Design":
            self.scan_requested = True

    def show_scan_preview(self):
        if self.result_image is None:
            return
        if self.result_window is None:
            self.result_window = tk.Toplevel(self.root)
            self.result_window.title("LEGO Scan Result")
            self.result_window.protocol("WM_DELETE_WINDOW", self.result_window.withdraw)
            self.result_window.bind("<Escape>", lambda _: self.result_window.withdraw())
            self.result_window.bind("<KeyPress-p>", self.key)
            self.result_window.bind("<KeyPress-s>", self.key)
            self.result_window.bind("<KeyPress-x>", self.key)
            height, width = self.result_image.shape[:2]
            size = fitted_size(width, height, min(width, self.root.winfo_screenwidth()-100),
                               min(height, self.root.winfo_screenheight()-100))
            self.result_window.geometry(f"{size[0]}x{size[1]}")
            self.result_panel = viewport(self.result_window)
            self.result_panel.pack(fill="both", expand=True)
            self.result_panel.bind("<Configure>", self.draw_scan_preview)
        self.result_window.deiconify()
        self.result_window.lift()
        self.draw_scan_preview()

    def draw_scan_preview(self, _event=None):
        if self.result_image is not None:
            set_image(self.result_panel, self.result_image)

    def set_result(self, path):
        preview = imread(str(path)) if path is not None else None
        self.result_image = None if preview is None else preview[:, :, ::-1].copy()
        self.result_button.configure(state="normal" if self.result_image is not None else "disabled")
        if self.result_image is not None:
            self.show_scan_preview()
        elif self.result_window is not None:
            self.result_window.withdraw()

    def toggle_pause(self):
        if self.mode == "Recovery paused":
            self.paused = False
        elif self.mode == "Assembly":
            self.paused = not self.paused
            self.pause_button.configure(text="Resume build" if self.paused else "Pause build")

    def restock_brick(self):
        if self.mode == "Recovery paused" and self.restock is not None:
            changed = self.restock()
            self.status.configure(text="Brick at stock. Press P for fresh checks."
                                  if changed else "Brick cannot be moved safely in this state.")

    def key(self, event):
        name = event.keysym
        if name == "F11":
            self.root.attributes("-fullscreen", not self.root.attributes("-fullscreen"))
        elif name == "Escape":
            self.root.attributes("-fullscreen", False)
        elif name.lower() == "v":
            self.request_scan()
        elif self.mode in ("Assembly", "Move to supply", "Recovery paused"):
            if name.lower() == "p":
                self.toggle_pause()
            elif name.lower() == "x":
                self.cancelled = True
            elif name.lower() == "s":
                self.restock_brick()
        elif self.mode == "Design":
            key = {"Left": glfw.KEY_LEFT, "Right": glfw.KEY_RIGHT, "Up": glfw.KEY_UP,
                   "Down": glfw.KEY_DOWN, "Return": glfw.KEY_ENTER, "space": glfw.KEY_SPACE,
                   "Delete": glfw.KEY_DELETE, "BackSpace": glfw.KEY_BACKSPACE,
                   "minus": glfw.KEY_MINUS, "equal": glfw.KEY_EQUAL}.get(name)
            if key is None and name in "06789" and len(name) == 1:
                key = ord(name)
            if key is not None or name == "5":
                try:
                    if name == "5":
                        from simulation.planning import from_editor
                        from_editor(self.editor)
                    else:
                        command(self.editor, key)
                except (ValueError, OSError) as exc:
                    self.editor.message = str(exc)
                self.describe_editor()

    def start_drag(self, event):
        self.drag = event.x, event.y

    def move(self, event, action):
        if self.drag is not None and self.mode != "Move to supply":
            scale = max(1, self.workcell.winfo_height())
            mujoco.mjv_moveCamera(self.model, action, (event.x-self.drag[0])/scale,
                                 (event.y-self.drag[1])/scale, self.camera)
            self.drag = event.x, event.y

    def zoom(self, event):
        if self.mode != "Move to supply":
            self.camera.distance = float(np.clip(self.camera.distance*.88**(event.delta/120), .05, 4.))

    def draw(self, *, force=False, qpos=None):
        now = monotonic()
        if self.closed or (not force and now-self.last_draw < DRAW_PERIOD):
            return
        self.last_draw = now
        if qpos is not None:
            self.data.qpos[:] = qpos
            mujoco.mj_fwdPosition(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
        draw_camera_mounts(self.renderer.scene, self.model, self.data, self.camera_mounts)
        rgb = self.renderer.render()
        self.last_workcell_image = rgb
        if self.transition_image is not None and self.transition_blend < 1.:
            blend = self.transition_blend
            rgb = addWeighted(self.transition_image, 1.-blend, rgb, blend, 0.)
        set_image(self.workcell, rgb)
        requested = [choice.get() for choice, _, _ in self.panels]
        if AUTO_OVERHEAD in requested and now >= self.next_overhead_check:
            self.overhead_name = self.overhead.choose(self.model, self.data)[0]
            self.next_overhead_check = now+OVERHEAD_PERIOD
        rendered = {}
        for selected, (_, _, panel) in zip(requested, self.panels, strict=True):
            if not selected:
                continue
            name = selected
            if selected == AUTO_OVERHEAD:
                name = self.overhead_name
            elif selected == FIXED_OVERHEAD:
                name = "overhead"
            if name not in rendered:
                self.feed_renderer.update_scene(self.data, camera=name, scene_option=self.options)
                rendered[name] = self.feed_renderer.render()
            set_image(panel, rendered[name])
            caption = f"Live alternate · {name}" if selected == AUTO_OVERHEAD and name != "overhead" else ""
            panel.itemconfigure(panel.caption, text=caption)

    def pump(self):
        if not self.closed:
            self.root.update()
        return not self.closed

    def close_renderers(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.feed_renderer is not None:
            self.feed_renderer.close()
            self.feed_renderer = None

    def close(self):
        if not self.closed:
            self.closed = True
            self.close_renderers()
            self.root.destroy()


class EmbeddedReplica:
    """Adapter for the existing assembly loop, keeping its display in the same Tk window."""

    def __init__(self, window, trial, names, primary, rehearsal_failure):
        self.window, self.trial = window, trial
        self.names, self.primary = names, primary
        self.rehearsal_failure = rehearsal_failure

    def __enter__(self):
        window = self.window
        model = workcell_display_model(self.trial.sim.model, window.editor.model)
        data = mujoco.MjData(model)
        animation = SupplyHandoff(self.trial, data)
        start_lookat = window.camera.lookat.copy()+animation.origin[:3, 3]
        start_camera = np.array([window.camera.distance, window.camera.azimuth, window.camera.elevation])
        lookat, overview = (FOUR_CAMERA_OVERVIEW if len(camera_mount_ids(model)) == 4
                            else (WORKCELL_LOOKAT, WORKCELL_CAMERA))
        end_camera = np.array(overview)
        end_camera[1] = start_camera[1]+(end_camera[1]-start_camera[1]+180.) % 360.-180.
        window.transition_image = (None if window.last_workcell_image is None
                                   else window.last_workcell_image.copy())
        window.attach(model, data, self.names, self.primary)
        window.set_mode("Move to supply")
        window.status.configure(text="Moving the scanned design to the pickup positions")
        start = monotonic()
        while self.is_running():
            elapsed = min(monotonic()-start, animation.duration)
            u = ease(elapsed/ZOOM_TIME)
            window.transition_blend = ease(elapsed/.23)
            animation.apply(elapsed)
            window.camera.lookat[:] = start_lookat+u*(lookat-start_lookat)
            window.camera.distance, window.camera.azimuth, window.camera.elevation = (
                start_camera+u*(end_camera-start_camera))
            mujoco.mj_fwdPosition(model, data)
            window.draw(force=elapsed >= animation.duration)
            if elapsed >= animation.duration:
                break
            sleep(.008)
        window.transition_image = None
        if self.is_running():
            window.set_mode("Assembly")
            if self.rehearsal_failure:
                window.toggle_pause()
                self.show(f"Rehearsal stopped. Press P to replay. {self.rehearsal_failure}")
        return self

    def __exit__(self, *_exc):
        return None

    def is_running(self):
        running = self.window.pump() and not self.window.cancelled
        if not running and self.window.cancelled:
            self.trial.recovery.halt(self.trial, Fault(Issue.CANCEL, "Cancelled"))
        return running

    def recovery_pause(self, fault):
        window = self.window
        window.paused = True
        window.restock = self.trial.operator_restock
        window.set_mode("Recovery paused")
        window.status.configure(text=str(fault))
        try:
            while window.paused:
                if not self.is_running():
                    raise ViewerClosed()
                window.draw(qpos=self.trial.sim.data.qpos)
                sleep(.02)
            if not self.is_running():
                raise ViewerClosed()
            return True
        finally:
            window.restock = None
            if not window.closed:
                window.set_mode("Assembly")

    def show(self, notice=""):
        window = self.window
        status = f"{self.trial.completed}/{len(self.trial.names)} placed · {self.trial.phase} · {self.trial.peak_press:.2f} N peak"
        if not window.closed and not window.cancelled:
            window.status.configure(text=f"{status}   {notice or ('Paused' if window.paused else '')}")
            window.draw(force=bool(notice), qpos=self.trial.sim.data.qpos)
        while window.paused and self.is_running():
            window.draw(qpos=self.trial.sim.data.qpos)
            sleep(.02)
