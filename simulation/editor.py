"""Manual, grid-guided editing of a live MuJoCo scene."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from planning.structure import PLATE_HALF, cells
from simulation.brick import HEIGHT, PITCH, STUD_HEIGHT, add_brick, numbers
from simulation.connections import Connections, add_welds

SAVE = Path(__file__).resolve().parents[1] / "builds" / "target.json"
NAMES = tuple(f"brick{i}" for i in range(1, 6))
INDICES = range(-PLATE_HALF, PLATE_HALF)
GRID = np.array([(i+.5, j+.5) for i in INDICES for j in INDICES]) * PITCH


def add_plate(world, centre=(0., 0., 0.), studs=GRID):
    """Fixed plate with the same stud clearance as a red brick."""
    plate = ET.SubElement(world, "body", name="plate",
                          pos=numbers(np.asarray(centre) - [0, 0, HEIGHT]))
    half = np.max(abs(studs), axis=0) + PITCH/2
    ET.SubElement(plate, "geom", type="box", pos=numbers([0, 0, HEIGHT/2]),
                  size=numbers([*half, HEIGHT/2]), rgba=".04 .23 .19 1")
    for xy in studs:
        ET.SubElement(plate, "geom", type="cylinder", size=".00235 .0008",
                      pos=numbers([*xy, HEIGHT+STUD_HEIGHT/2]), rgba=".09 .42 .32 1")


def make_model(*, cameras=()):
    root = ET.fromstring("""<mujoco model="Assembly workbench">
        <option timestep=".0005" integrator="implicitfast" cone="elliptic" impratio="5"/>
        <visual><map znear=".005"/><headlight ambient=".4 .4 .4"/></visual>
        <statistic extent=".2" center="0 0 .02"/>
        <worldbody>
          <light pos=".04 -.08 .25" dir="0 0 -1"/>
          <geom name="floor" type="box" pos="0 0 -.02" size=".3 .3 .0104" rgba=".13 .18 .24 1"/>
        </worldbody></mujoco>""")
    world = root.find("worldbody")
    for camera in cameras:
        ET.SubElement(world, "camera", camera)
    add_plate(world)
    for i, name in enumerate(NAMES):
        add_brick(world, name, (i*.05, 0, -.10))
    add_welds(root, ("plate", *NAMES))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Editor:
    def __init__(self, model=None):
        self.model = make_model() if model is None else model
        self.data = mujoco.MjData(self.model)
        self.visuals = [(self.model.geom_bodyid == self.model.body(n).id)
                        & (self.model.geom_group == 2) for n in NAMES]
        self.plate = self.model.body("plate").id
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.links = Connections(self.model, ("plate", *NAMES), plates={self.plate: GRID})
        self.placed = {}
        self.selected = self.held = None
        self.cursor = (0, 0, 0)
        self.message = "6 adds a brick"
        self.refresh()

    def refresh(self):
        for i, mask in enumerate(self.visuals):
            color = (.76, .021, .014, 1) if i in self.placed else (0, 0, 0, 0)
            if i == self.selected:
                color = (1, .36, .035, .75 if i == self.held else 1)
            self.model.geom_rgba[mask] = color
        self.guide()
        mujoco.mj_forward(self.model, self.data)

    def guide(self):
        # Only unused slots and the one explicitly held brick are controlled.
        for i in range(len(NAMES)):
            if i in self.placed:
                continue
            self.data.qvel[6*i:6*i+6] = 0
            q = self.data.qpos[7*i:7*i+7]
            if i == self.held:
                x, y, turn = self.cursor
                z = max([-HEIGHT] + [self.pose(j)[2] for j in self.placed])
                angle = turn*np.pi/4
                q[:] = x*PITCH, y*PITCH, z+HEIGHT+.007, np.cos(angle), 0, 0, np.sin(angle)
            else:
                q[:] = self.model.qpos0[7*i:7*i+7]

    def pose(self, i):
        return self.data.qpos[7*i:7*i+7]

    def tick(self, press=None):
        self.guide()
        if press is not None:
            self.data.body(NAMES[press]).xfrc_applied[2] = -.18
        mujoco.mj_step(self.model, self.data)
        self.links.update(self.data)
        if press is not None:
            self.data.body(NAMES[press]).xfrc_applied[2] = 0

    def move(self, x, y, turn):
        if self.held is None:
            raise ValueError("Add or pick up a brick first")
        if any(a not in INDICES or b not in INDICES for a, b in cells(x, y, turn)):
            raise ValueError("Edge of plate")
        self.cursor = (x, y, turn)
        self.refresh()

    def add(self):
        if self.held is not None or len(self.placed) >= 5:
            raise ValueError("Release the held brick or remove one first")
        self.selected = self.held = next(i for i in range(5) if i not in self.placed)
        self.refresh()

    def release(self, press=True):
        if self.held is None:
            raise ValueError("No brick in hand")
        i = self.held
        self.placed[i] = self.cursor
        self.held = None
        self.refresh()
        if press:
            for _ in range(150):
                self.tick()
            for _ in range(100):
                self.tick(i)
            for _ in range(120):
                self.tick()
        self.message = "Connected" if self.attached(i) else "Free brick"

    def attached(self, i):
        return self.links.connected(self.plate, self.model.body(NAMES[i]).id)

    def select(self):
        if self.held is not None or not self.placed:
            raise ValueError("Release a brick first")
        ids = list(self.placed)
        self.selected = ids[(ids.index(self.selected)+1) % len(ids)]
        self.refresh()

    def supporting(self, i):
        """Check live contacts and bonds. A drop can move far from its cursor."""
        mujoco.mj_forward(self.model, self.data)
        body = self.model.body(NAMES[i]).id
        above = {self.model.body(NAMES[j]).id for j in self.placed
                 if self.pose(j)[2] > self.pose(i)[2] + HEIGHT/2}
        for edge in self.links.held:
            pair = self.links.pairs[edge]
            if body in pair and above.intersection(pair) and self.data.eq_active[edge]:
                return True
        for contact in self.data.contact:
            a, b = self.model.geom_bodyid[contact.geom]
            if ((a == body and b in above) or (b == body and a in above)):
                # A side contact between neighbours does not carry a load.
                if abs(contact.frame[2]) > .5:
                    return True
        return False

    def lift(self, remove=False):
        i = self.selected
        if i is None:
            raise ValueError("No brick selected")
        if i in self.placed:
            if self.supporting(i):
                raise ValueError("Remove the brick above first")
            body = self.model.body(NAMES[i]).id
            for edge, pair in self.links.pairs.items():
                if body in pair:
                    self.data.eq_active[edge] = False
                    self.links.held.pop(edge, None)
                    self.links.timer[edge] = 0.
            self.cursor = self.placed.pop(i)
        self.held = i
        if remove:
            self.held = None
            self.selected = next(iter(self.placed), None)
        self.refresh()

    def layout(self):
        from simulation.target import extract
        measured = extract(self).measured
        rows = []
        for i in self.placed:
            b = measured[NAMES[i]]
            rows.append([b.x, b.y, b.yaw, b.layer])
        return rows

    def save(self, path=SAVE):
        content = json.dumps({"version": 1, "placements": self.layout()}, indent=2)
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(content, encoding="utf8")
        temp.replace(path)
        self.message = "Saved " + path.name

    def instructions(self):
        """Preserve the user's exact placement order for the Phase 2 demonstration."""
        rows = self.layout()
        if len(rows) > 3:
            raise ValueError("Manual replay supports 1-3 bricks. Use 4 for a planned build.")
        return [(x, y, layer, yaw) for x, y, yaw, layer in rows]

    def load(self, path=SAVE):
        obj = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(obj, dict) or obj.get("version") != 1:
            raise ValueError("Invalid save format")
        rows = obj.get("placements")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 5:
            raise ValueError("Expected one to five bricks")
        # Try a physical replay in isolation before replacing the live scene.
        other = Editor()
        for row in rows:
            if (not isinstance(row, list) or len(row) != 4 or
                    any(type(v) is not int for v in row) or row[2] not in (0, 90)):
                raise ValueError("Invalid brick")
            other.add()
            other.move(row[0], row[1], row[2]//90)
            other.release()
        if other.layout() != rows:
            raise ValueError("Could not reproduce layout")
        self.reset()
        self.placed = other.placed
        self.selected = other.selected
        self.cursor = other.cursor
        self.data.qpos[:] = other.data.qpos
        self.data.qvel[:] = other.data.qvel
        self.model.eq_data[:] = other.model.eq_data
        self.data.eq_active[:] = other.data.eq_active
        self.links.held = other.links.held.copy()
        self.refresh()
        self.message = "Loaded " + path.name


def command(editor, key, path=SAVE):
    import glfw
    x, y, turn = editor.cursor
    editor.message = ""
    if key == glfw.KEY_6:
        editor.add()
    elif key == glfw.KEY_7:
        editor.move(x, y, 1-turn)
    elif key == glfw.KEY_8:
        editor.select()
    elif key == glfw.KEY_9:
        editor.lift()
    elif key == glfw.KEY_DELETE:
        editor.lift(remove=True)
    elif key in (glfw.KEY_0, glfw.KEY_BACKSPACE):
        editor.reset()
    elif key == glfw.KEY_ENTER:
        editor.release()
    elif key == glfw.KEY_SPACE:
        editor.release(False)
    elif key == glfw.KEY_MINUS:
        editor.save(path)
    elif key == glfw.KEY_EQUAL:
        editor.load(path)
    else:
        moves = {glfw.KEY_LEFT: (-1, 0), glfw.KEY_RIGHT: (1, 0),
                 glfw.KEY_UP: (0, 1), glfw.KEY_DOWN: (0, -1)}
        if key in moves:
            dx, dy = moves[key]
            editor.move(x+dx, y+dy, turn)


def run_editor(*, editor=None, vision_scan=None, vision_tick=None):
    from queue import SimpleQueue
    from time import perf_counter, sleep

    import mujoco.viewer
    editor = Editor() if editor is None else editor
    keys = SimpleQueue()
    help_text = ("6 Add   Arrows Move   7 Rotate   Enter Press   Space Drop\n"
                 "8 Select   9 Pick up   Del Remove   Backspace/0 Reset   - Save   = Load\n"
                 "5 Plan + export   4 Run planned order   . Run manual order")
    if vision_scan is not None:
        help_text += "\nV Capture cameras and run YOLO"
    print(help_text, flush=True)
    with mujoco.viewer.launch_passive(editor.model, editor.data, key_callback=keys.put,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, .012]
            viewer.cam.distance = .15
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -54
            viewer.opt.geomgroup[3] = 0
        last_time = editor.data.time
        while viewer.is_running():
            start = perf_counter()
            with viewer.lock():
                # Some viewer builds consume Backspace and reset only mjData.
                if editor.data.time < last_time:
                    editor.reset()
                while not keys.empty():
                    try:
                        key = keys.get()
                        if key == ord("V") and vision_scan is not None:
                            vision_scan(editor)
                            continue
                        if key in (ord("4"), ord("5")):
                            from simulation.planning import from_editor
                            viewer.opt.geomgroup[key-ord("0")] = 0
                            instructions = from_editor(editor, execute=key == ord("4"), include_target=True)
                            if instructions is not None:
                                return instructions
                            continue
                        if key == ord("."):
                            return editor.instructions()
                        command(editor, key)
                    except (ValueError, OSError) as exc:
                        editor.message = str(exc)
                    viewer.opt.geomgroup[0] = 1
                for _ in range(12):
                    editor.tick()
                if vision_tick is not None:
                    vision_tick(editor)
                last_time = editor.data.time
                i = editor.selected
                info = "Empty plate"
                if i is not None:
                    if editor.held is not None:
                        x, y, turn = editor.cursor
                        info = f"In hand #{i+1}   ({x}, {y})   {90*turn} deg"
                    else:
                        x, y = np.rint(editor.pose(i)[:2] / PITCH).astype(int)
                        rot = editor.data.body(NAMES[i]).xmat
                        yaw = round(np.degrees(np.arctan2(rot[3], rot[0]))) % 180
                        info = f"Selected #{i+1}   ({x}, {y})   {yaw} deg"
                count = sum(editor.attached(j) for j in editor.placed)
            viewer.set_texts([(None, None, f"{info}    {len(editor.placed)}/5 placed, {count} connected\n{editor.message}", ""),
                              (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, help_text, "")])
            viewer.sync()
            sleep(max(0, 1/60 - (perf_counter()-start)))
