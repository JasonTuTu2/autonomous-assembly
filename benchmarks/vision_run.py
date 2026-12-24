"""Replay accepted learned-mask targets through simulated visual assembly."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from time import perf_counter

from planning.structure import Target
from robotics.recovery import Fault
from simulation.vision_assembly import run


def evaluate(report, *, visual_pickup, visual_align, close_align=False, rehearse=False):
    rows = {}
    for name, scene in report["yolo_masks"]["scenes"].items():
        if "layout" not in scene:
            rows[name] = dict(status="perception rejected", detail=scene["reason"])
            continue
        start = perf_counter()
        trace = StringIO()
        verified = "verified" if scene["status"] == "correct" else "wrong target assembled"
        try:
            target = Target.loads(json.dumps(scene["layout"]))
            with redirect_stdout(trace):
                if rehearse:
                    from simulation.planning import structural_plan
                    from simulation.rehearsal import rehearsal

                    plan = structural_plan(target, robot=True)
                    instructions = rehearsal(target, plan.order, plan.instructions())
                    row = dict(status=verified, grips=[step[4] for step in instructions])
                else:
                    trial = run(target, visual_pickup=visual_pickup, visual_align=visual_align,
                                close_align=close_align)
                    row = dict(status=verified, mm=trial.error_mm, degrees=trial.angle_deg,
                               peak_press_n=trial.peak_press, simulated_s=trial.sim.data.time)
        except (Fault, ValueError) as exc:
            row = dict(status="assembly rejected", detail=str(exc))
        rows[name] = dict(**row, wall_s=round(perf_counter()-start, 3),
                          trace=trace.getvalue().splitlines())
        print(name, row["status"], row.get("detail", ""), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--visual-pickup", action="store_true")
    parser.add_argument("--visual-align", action="store_true")
    parser.add_argument("--close-align", action="store_true")
    parser.add_argument("--rehearse", action="store_true",
                        help="Evaluate the simulator-assisted grip rehearsal used by live autoplay")
    args = parser.parse_args()
    if args.close_align and not args.visual_align:
        parser.error("--close-align requires --visual-align")
    if args.rehearse and (args.visual_pickup or args.visual_align):
        parser.error("--rehearse is the simulator-assisted comparison")
    report = json.loads(args.report.read_text(encoding="utf8"))
    with args.output.open("x", encoding="utf8") as output:
        rows = evaluate(report, visual_pickup=args.visual_pickup, visual_align=args.visual_align,
                        close_align=args.close_align, rehearse=args.rehearse)
        json.dump(rows, output, indent=2)
    print(f"Verified {sum(row['status'] == 'verified' for row in rows.values())}/{len(rows)} scenes")


if __name__ == "__main__":
    main()
