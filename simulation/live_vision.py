"""Build in MuJoCo and scan the current plate with YOLO in WSL."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from threading import Thread

import numpy as np

from simulation.cameras import camera_editor, capture
from simulation.editor import run_editor

ROOT = Path(__file__).resolve().parents[1]
WSL = ["wsl.exe", "-d", "Ubuntu-24.04"]
PYTHON = "/home/jz146/venvs/autonomous-assembly-ml/bin/python"


def launch_build(target):
    """Open the viewer against this scan, with output beside the scan."""
    with (target.parent / "build.log").open("wb") as log:
        return subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "main.py"), "--build-target", str(target),
             "--autoplay", "--rehearse"],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)


def report(directory, *, auto_build=True):
    try:
        root = subprocess.check_output(
            [*WSL, "--exec", "wslpath", "-a", "-u", ROOT.as_posix()], text=True, timeout=30).strip()
        subprocess.run([*WSL, "--cd", root, "--exec", PYTHON, "-m", "perception.scan_preview",
                        str(directory.relative_to(ROOT).as_posix())], check=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Vision scan failed: {exc}", flush=True)
        return
    try:
        os.startfile(str(directory / "preview.png"))
    except OSError as exc:
        print(f"Could not open preview: {exc}", flush=True)
    target = directory / "target.json"
    if auto_build and target.is_file():
        try:
            launch_build(target)
            print(f"Rehearsing the build. Viewer opens on success. Log: {directory / 'build.log'}", flush=True)
        except OSError as exc:
            print(f"Could not open robot viewer: {exc}", flush=True)


def capture_build(editor, directory):
    """Export only RGB and calibration. Use the training-style neutral background."""
    colors = editor.model.geom_rgba.copy()
    try:
        editor.model.geom_rgba[editor.model.geom_group == 0, :3] = .24
        for i in editor.placed:
            editor.model.geom_rgba[editor.visuals[i]] = (.76, .021, .014, 1.)
        frames = capture(editor)
    finally:
        editor.model.geom_rgba[:] = colors
    np.savez_compressed(
        directory / "capture.npz",
        rgb=np.stack([f.rgb for f in frames]),
        camera_names=[f.camera.name for f in frames],
        focal_px=[f.camera.focal for f in frames],
        camera_center_m=np.stack([f.camera.center for f in frames]),
        camera_axes_in_plate=np.stack([f.camera.axes for f in frames]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-only", action="store_true",
                        help="Show the scan without automatically starting the robot viewer")
    args = parser.parse_args()
    output = ROOT / "builds" / "live-vision"
    output.mkdir(parents=True, exist_ok=True)
    worker = None

    def scan(editor):
        nonlocal worker
        if editor.held is not None or not editor.placed:
            raise ValueError("Place at least one brick and release the held brick before scanning")
        if worker is not None and worker.is_alive():
            raise ValueError("The previous vision scan is still running")
        directory = Path(mkdtemp(prefix="scan-", dir=output))
        capture_build(editor, directory)
        print(f"Vision scan saved in {directory}", flush=True)
        editor.message = "RGB captured. Watch the terminal and preview for YOLO results."
        worker = Thread(target=report, args=(directory,),
                        kwargs={"auto_build": not args.preview_only}, daemon=True)
        worker.start()

    run_editor(editor=camera_editor(), vision_scan=scan)


if __name__ == "__main__":
    main()
