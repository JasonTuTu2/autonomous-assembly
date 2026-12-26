"""Replay prior insertion failures with and without end-face dots on every brick."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
import json
from pathlib import Path

from planning.structure import Target
from robotics.assembly import MAX_PRESS
from simulation.apriltag_demo import compare_target
from simulation.dot_marker_demo import END_FACE_DOTS, END_FACE_NORMALS, decorate, estimate
from simulation.planning import structural_plan


def replay(name, layout, mode):
    target = Target.loads(json.dumps(layout))
    trace = StringIO()
    with redirect_stdout(trace):
        rows = structural_plan(target, robot=True).instructions()
        trials = compare_target(
            target, rows, decoration=partial(decorate, dots=END_FACE_DOTS, normals=END_FACE_NORMALS),
            estimator=partial(estimate, dots=END_FACE_DOTS, normals=END_FACE_NORMALS,
                              intensity_centers=True),
            fallback=mode != "paired", compliant=mode in ("compliant", "spring-only"),
            force_guided=mode in ("compliant", "force-only"),
            trace_seating=mode != "paired", modes=(False, True) if mode == "paired" else (True,))
    return name, dict(instructions=rows, trials=trials, log=trace.getvalue().splitlines())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("failed_pairs", type=Path, help="Report enumerating the prior insertion failures")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=("paired", "hybrid", "compliant", "spring-only", "force-only"),
                        default="paired")
    args = parser.parse_args()

    layouts = json.loads(args.layouts.read_text(encoding="utf8"))["yolo_masks"]["scenes"]
    previous = json.loads(args.failed_pairs.read_text(encoding="utf8"))
    report = dict(abort_threshold_n=MAX_PRESS, held_resolution=[640, 480],
                  dots_m=END_FACE_DOTS.tolist(), mode=args.mode, scenes={})
    with args.output.open("x", encoding="utf8"):
        pass
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(replay, name, layouts[name]["layout"], args.mode) for name in sorted(previous)]
        for future in as_completed(futures):
            name, result = future.result()
            report["scenes"][name] = result
            args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
            summary = ", ".join(f"{mode}: {'verified' if row['verified'] else row['fault']}"
                                for mode, row in result["trials"].items())
            print(name, summary, flush=True)
    for mode in ("unmarked", "marked") if args.mode == "paired" else ("marked",):
        count = sum(scene["trials"][mode]["verified"] for scene in report["scenes"].values())
        print(f"{mode}: {count}/{len(previous)} verified", flush=True)


if __name__ == "__main__":
    main()
