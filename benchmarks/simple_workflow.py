"""Exercise the editor, three-view YOLO scan and RGB assembly on simple layouts."""
import argparse
from datetime import datetime, timezone
import json
from queue import SimpleQueue

from planning.structure import Brick, Target
from robotics.assembly import MAX_PRESS
from robotics.recovery import Fault
from simulation.cameras import CAMERAS, THIRD_VIEW, SimulationCameraStream, settled_scene
from simulation.live_vision import ROOT, ScanResult, build_output, prepare_scan, save_scan, scan_frames
from simulation.vision_assembly import run


LAYOUTS = {
    "single-edge": ((3, 1, 0, 90),),
    "separated-pair": ((-2, -2, 0, 0), (2, 2, 0, 90)),
    "flush-edge-pair": ((-2, -3, 0, 0), (-2, -1, 0, 0)),
    "flat-t": ((0, 0, 0, 0), (3, 0, 0, 90)),
    "corner-stack": ((-3, -2, 0, 90), (-3, -2, 1, 90)),
    "crossed-stack": ((0, 0, 0, 0), (0, 0, 1, 90)),
    "bridge": ((-2, 0, 0, 90), (2, 0, 0, 90), (0, 0, 1, 0)),
}


def replay(directory, placements):
    directory.mkdir()
    expected = Target(tuple(Brick(*row) for row in placements))
    try:
        editor, physical = settled_scene([(x, y, yaw//90) for x, y, _, yaw in placements], third=True)
        if physical != expected:
            return dict(status="editor mismatch", expected=expected.dumps(), actual=physical.dumps())
        editor.save(directory / "design.json")
        with SimulationCameraStream(editor, names=(*CAMERAS, THIRD_VIEW)) as stream:
            save_scan(directory, scan_frames(editor, stream))
    except (ValueError, RuntimeError, OSError) as exc:
        return dict(status="editor or capture failed", detail=str(exc))

    results = SimpleQueue()
    prepare_scan(directory, results, preview_only=False, camera_guided=True)
    result = results.get_nowait()
    if not isinstance(result, ScanResult):  # The preview path arrives before the final result.
        result = results.get_nowait()
    if result.target is None:
        return dict(status="scan rejected", detail=result.notice)
    if result.target != expected:
        return dict(status="wrong target accepted", expected=expected.dumps(), actual=result.target.dumps())
    if result.plan is None:
        return dict(status="planning failed", detail=result.notice)

    try:
        with build_output(directory / "build.log", "a"):
            trial = run(result.target, plan=result.plan, visual_pickup=True, visual_align=True,
                        pose_fit="contour", checkpoint_path=directory / "recovery-checkpoint.json")
    except (Fault, ValueError, OSError) as exc:
        return dict(status="build failed", detail=str(exc), **getattr(exc, "replica", {}))
    status = "build failed"
    if trial.phase == "verified" and trial.completed == len(expected.bricks) and trial.peak_press <= MAX_PRESS:
        status = "verified"
    return dict(status=status, placed=trial.completed, mm=trial.error_mm, degrees=trial.angle_deg,
                peak_press_n=float(trial.peak_press))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=LAYOUTS, help="Replay only this layout, repeatable")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    root = ROOT / "builds" / "simple-workflow" / timestamp
    root.mkdir(parents=True)
    print(f"Writing replay artifacts to {root}", flush=True)
    report = {}
    for name in dict.fromkeys(args.case or LAYOUTS):
        print(f"Replaying {name}", flush=True)
        result = report[name] = replay(root / name, LAYOUTS[name])
        (root / "report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
        print(name, result, flush=True)
    return int(any(result["status"] != "verified" for result in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
