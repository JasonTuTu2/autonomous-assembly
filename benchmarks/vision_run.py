"""Replay accepted learned-mask targets through simulated visual assembly."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from time import perf_counter

from planning.structure import Target
from robotics.recovery import Fault
from simulation.vision_assembly import run


def evaluate(report, *, visual_pickup, visual_align, close_align=False, rehearse=False,
             grip_attempts=1, pose_fit="bounds", workers=1, cases=None, checkpoint=None):
    scenes = report["yolo_masks"]["scenes"]
    names = tuple(scenes) if cases is None else tuple(cases)
    if not names or set(names)-scenes.keys():
        raise ValueError("Case list must name scenes present in the layout report")
    options = dict(visual_pickup=visual_pickup, visual_align=visual_align, close_align=close_align,
                   rehearse=rehearse, grip_attempts=grip_attempts, pose_fit=pose_fit)
    rows = {}

    def record(name, row):
        rows[name] = row
        print(name, row["status"], row.get("detail", ""), flush=True)
        if checkpoint is not None:
            checkpoint(rows)

    if workers == 1:
        for name in names:
            record(name, replay_scene(scenes[name], options))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(replay_scene, scenes[name], options): name for name in names}
            for future in as_completed(pending):
                record(pending[future], future.result())
    return {name: rows[name] for name in names}


def replay_scene(scene, options):
    if "layout" not in scene:
        return dict(status="perception rejected", detail=scene["reason"])
    start = perf_counter()
    trace = StringIO()
    verified = "verified" if scene["status"] == "correct" else "wrong target assembled"
    try:
        target = Target.loads(json.dumps(scene["layout"]))
        with redirect_stdout(trace):
            if options["rehearse"]:
                from simulation.planning import structural_plan
                from simulation.rehearsal import rehearsal

                plan = structural_plan(target, robot=True)
                instructions = rehearsal(target, plan.order, plan.instructions())
                row = dict(status=verified, grips=[step[4] for step in instructions])
            else:
                trial = run(target, **{key: arg for key, arg in options.items() if key != "rehearse"})
                row = dict(status=verified, mm=trial.error_mm, degrees=trial.angle_deg,
                           peak_press_n=trial.peak_press, simulated_s=trial.sim.data.time,
                           camera=trial.camera_metrics, phase=trial.phase, placed=trial.completed,
                           connected=trial.completed, retries=sum(trial.recovery.attempts.values()))
    except Fault as exc:
        row = dict(status="assembly rejected", detail=str(exc), issue=exc.issue.value,
                   **getattr(exc, "replica", {}))
    except ValueError as exc:
        row = dict(status="assembly rejected", detail=str(exc), phase="planning")
    return dict(**row, wall_s=round(perf_counter()-start, 3), trace=trace.getvalue().splitlines())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--visual-pickup", action="store_true")
    parser.add_argument("--visual-align", action="store_true")
    parser.add_argument("--close-align", action="store_true")
    parser.add_argument("--rehearse", action="store_true",
                        help="Evaluate the simulator-assisted grip rehearsal used by live autoplay")
    parser.add_argument("--grip-attempts", type=int, default=1,
                        help="Limit checked grip trials for camera-guided motion")
    parser.add_argument("--pose-fit", choices=("bounds", "contour", "auto"), default="bounds")
    parser.add_argument("--cases-from", type=Path, help="Replay only names in an archived result file")
    parser.add_argument("--workers", type=int, default=1, help="Number of isolated MuJoCo processes")
    args = parser.parse_args()
    if args.close_align and not args.visual_align:
        parser.error("--close-align requires --visual-align")
    if args.rehearse and (args.visual_pickup or args.visual_align):
        parser.error("--rehearse is the simulator-assisted comparison")
    if args.grip_attempts < 1 or (args.rehearse and args.grip_attempts != 1):
        parser.error("--grip-attempts requires a positive limit for camera-guided trials")
    if args.pose_fit != "bounds" and (not args.visual_align or args.close_align):
        parser.error("Contour fitting requires standard RGB alignment")
    if args.workers < 1:
        parser.error("--workers must be positive")
    report = json.loads(args.report.read_text(encoding="utf8"))
    cases = None
    if args.cases_from:
        archived = json.loads(args.cases_from.read_text(encoding="utf8"))
        cases = archived.get("scenes", archived)
        if not cases or set(cases)-report["yolo_masks"]["scenes"].keys():
            parser.error("--cases-from must name scenes present in the layout report")
    with args.output.open("x", encoding="utf8") as output:
        json.dump({}, output)

    def checkpoint(rows):
        temporary = args.output.with_suffix(args.output.suffix+".tmp")
        temporary.write_text(json.dumps(rows, indent=2)+"\n", encoding="utf8")
        temporary.replace(args.output)

    rows = evaluate(report, visual_pickup=args.visual_pickup, visual_align=args.visual_align,
                    close_align=args.close_align, rehearse=args.rehearse,
                    grip_attempts=args.grip_attempts, pose_fit=args.pose_fit,
                    workers=args.workers, cases=cases, checkpoint=checkpoint)
    checkpoint(rows)
    print(f"Verified {sum(row['status'] == 'verified' for row in rows.values())}/{len(rows)} scenes")


if __name__ == "__main__":
    main()
