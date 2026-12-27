"""Build in MuJoCo and scan the current plate with YOLO in WSL."""
import argparse
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
from tempfile import mkdtemp
from threading import Thread
from time import monotonic, sleep

from perception.camera_recording import save_capture
from planning.sequence import Plan
from planning.structure import Target
from robotics.recovery import Fault
from simulation.cameras import WORKCELL_CAPTURE_RESOLUTION, CAMERAS, THIRD_VIEW, SimulationCameraStream, camera_editor
from simulation.live_workcell import EmbeddedReplica, LiveWorkcell
from simulation.planning import structural_plan
from simulation.rehearsal import RehearsalRejected, rehearsal
from simulation.vision_assembly import ViewerClosed, build_replica, run

ROOT = Path(__file__).resolve().parents[1]
WSL = ["wsl.exe", "-d", "Ubuntu-24.04"]
PYTHON = "/home/jz146/venvs/autonomous-assembly-ml/bin/python"


class BuildOutput:
    def __init__(self, log, terminal):
        self.log = log
        self.terminal = terminal

    def write(self, message):
        written = self.log.write(message)
        if self.terminal is not None:
            self.terminal.write(message)
            if "\n" in message:
                self.terminal.flush()
        return written

    def flush(self):
        self.log.flush()
        if self.terminal is not None:
            self.terminal.flush()


@contextmanager
def build_output(path, mode):
    with path.open(mode, encoding="utf8", buffering=1) as log:
        with redirect_stdout(BuildOutput(log, sys.stdout)):
            yield


@dataclass
class ScanResult:
    directory: Path
    notice: str = ""
    target: Target | None = None
    plan: Plan | None = None
    rows: tuple = ()
    rehearsal_failure: str = ""


def prepare_scan(directory, results, *, preview_only, camera_guided):
    """Run inference and plan off the Tk thread. Only pass results to the window."""
    result = ScanResult(directory)
    try:
        flags = subprocess.CREATE_NO_WINDOW
        root = subprocess.check_output(
            [*WSL, "--exec", "wslpath", "-a", "-u", ROOT.as_posix()], text=True, timeout=30,
            creationflags=flags).strip()
        with (directory / "scan.log").open("wb") as log:
            subprocess.run([*WSL, "--cd", root, "--exec", PYTHON, "-m", "perception.scan_preview",
                            directory.relative_to(ROOT).as_posix()], check=True, timeout=120,
                           stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        preview = directory / "preview.png"
        if preview.is_file():
            results.put(preview)
        path = directory / "target.json"
        if not path.is_file():
            result.notice = "Layout withheld. Inspect the scan result and try again."
        elif preview_only:
            result.notice = "Layout accepted. Open the scan result to inspect the masks."
        else:
            result.target = Target.loads(path.read_text(encoding="utf8"))
            with build_output(directory / "build.log", "w"):
                result.plan = structural_plan(result.target, robot=True, prefer_open_slots=camera_guided)
                result.rows = tuple(result.plan.instructions())
                if not camera_guided:
                    try:
                        result.rows = rehearsal(result.target, result.plan.order, result.rows)
                    except RehearsalRejected as exc:
                        print(exc, flush=True)
                        result.rehearsal_failure = exc.planned_failure or str(exc)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        result.plan = None
        result.notice = f"Scan or planning stopped. {exc}"
    finally:
        results.put(result)


def show_build(window, result, args):
    """Run the normal controller with the existing window as its presentation layer."""
    window.cancelled = False
    window.paused = False
    window.pause_button.configure(text="Pause build")

    def view(trial, names, primary):
        return EmbeddedReplica(window, trial, names, primary, result.rehearsal_failure)

    log_path = result.directory / "build.log"
    print(f"Starting assembly. Log: {log_path}", flush=True)
    try:
        with build_output(log_path, "a"):
            try:
                if args.camera_guided:
                    trial = run(result.target, plan=result.plan, visual_pickup=True, visual_align=True,
                                pose_fit="contour", viewer_factory=view, rework_top=args.rework_top,
                                guard_seating=args.guard_seating,
                                spare_stock=args.spare_stock,
                                vision_only_seating=args.vision_only_seating,
                                checkpoint_path=result.directory / "recovery-checkpoint.json",
                                images=result.directory / "replica" if args.rework_top else None)
                else:
                    trial = build_replica(result.target, result.rows, None, False, False, False, False,
                                          viewer_factory=view, verify_rgb=False,
                                          checkpoint_path=result.directory / "recovery-checkpoint.json")
                notice = f"Build verified · {trial.error_mm:.3f} mm · {trial.angle_deg:.3f}°"
            except ViewerClosed:
                notice = "Build cancelled"
            except (Fault, ValueError, OSError) as exc:
                notice = str(exc)
            print(notice, flush=True)
    except OSError as exc:
        notice = str(exc)
        print(notice, flush=True)
    if not window.closed:
        window.set_mode("Build finished")
        window.status.configure(text=notice)


def scan_frames(editor, stream):
    """Freeze the calibrated scan with the appearance used during training."""
    colors = editor.model.geom_rgba.copy()
    try:
        editor.model.geom_rgba[editor.model.geom_group == 0, :3] = .24
        for i in editor.placed:
            editor.model.geom_rgba[editor.visuals[i]] = (.76, .021, .014, 1.)
        return stream.checkpoint(monotonic(), stream.frames.names)
    finally:
        editor.model.geom_rgba[:] = colors


def save_scan(directory, frames):
    save_capture(directory / "capture.npz", frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-only", action="store_true",
                        help="Show the scan without automatically starting the robot viewer")
    parser.add_argument("--third-view", action=argparse.BooleanOptionalAction, default=True,
                        help="Include the opposite oblique camera (enabled by default)")
    parser.add_argument("--camera-guided", action="store_true",
                        help="Use RGB pickup and placement feedback for the build after scanning")
    parser.add_argument("--rework-top", action="store_true",
                        help="Screen repair of an isolated final top-brick error in a camera-guided build")
    parser.add_argument("--guard-seating", action="store_true",
                        help="Start ordinary camera-guided placements with the slower guided press")
    parser.add_argument("--vision-only-seating", action="store_true",
                        help="Rehearse bounded seating and RGB verification without simulated force-based decisions")
    parser.add_argument("--spare-stock", action="store_true",
                        help="Load a spare brick when the camera-guided build has an empty stock slot")
    args = parser.parse_args()
    if args.vision_only_seating:
        if args.rework_top or args.guard_seating or args.spare_stock:
            parser.error("--vision-only-seating uses its own recovery and press routine")
        if not args.third_view:
            parser.error("--vision-only-seating shares all three editor cameras")
        args.camera_guided = True
    if args.preview_only and args.camera_guided:
        parser.error("--camera-guided requires starting a build")
    if (args.rework_top or args.guard_seating or args.spare_stock) and not args.camera_guided:
        parser.error("--rework-top, --guard-seating and --spare-stock require --camera-guided")
    output = ROOT / "builds" / "live-vision"
    output.mkdir(parents=True, exist_ok=True)
    editor = camera_editor(third=args.third_view, shared_workcell=args.vision_only_seating)
    names = (*CAMERAS, THIRD_VIEW) if args.third_view else tuple(CAMERAS)
    window = LiveWorkcell(editor, names)
    results = SimpleQueue()
    try:
        stream_options = {"resolution": WORKCELL_CAPTURE_RESOLUTION} if args.vision_only_seating else {}
        with SimulationCameraStream(editor, names=names, **stream_options) as stream:
            while window.pump():
                if window.mode == "Design":
                    for _ in range(12):
                        editor.tick()
                    if window.scan_requested:
                        window.scan_requested = False
                        if editor.held is not None or not editor.placed:
                            editor.message = "Place at least one brick and release the held brick before scanning."
                            window.describe_editor()
                        else:
                            directory = Path(mkdtemp(prefix="scan-", dir=output))
                            save_scan(directory, scan_frames(editor, stream))
                            window.set_mode("Scanning")
                            window.set_result(None)
                            window.status.configure(text="Checking the camera views and planning the build")
                            print(f"Vision scan saved in {directory}", flush=True)
                            Thread(target=prepare_scan, args=(directory, results), daemon=True,
                                   kwargs={"preview_only": args.preview_only,
                                           "camera_guided": args.camera_guided}).start()
                try:
                    result = results.get_nowait()
                except Empty:
                    pass
                else:
                    if isinstance(result, Path):
                        window.set_result(result)
                    elif result.plan is not None:
                        show_build(window, result, args)
                    else:
                        window.set_mode("Design")
                        window.status.configure(text=result.notice)
                window.draw()
                sleep(.01)
    finally:
        window.close()


if __name__ == "__main__":
    main()
