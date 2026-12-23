"""Run frozen unordered targets. All motion orders come from the planner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from planning.structure import Brick, Target
from robotics.assembly import Assembly, SUPPLY
from robotics.recovery import Issue
from robotics.verification import inspect
from simulation.planning import structural_plan

ROOT = Path(__file__).parent


def evaluate(case):
    row = dict(name=case["name"], group=case["group"], count=len(case["poses"]),
               supply=case["supply"], planned=False, success=False, reason="",
               planning_s=None, execution_s=None, simulated_s=None, horizontal_mm=None,
               degrees=None, failed_grasps=0, failed_insertions=0, collisions=0, retries=0)
    supply = [SUPPLY[i] for i in case["supply"]]
    start = perf_counter()
    try:
        target = Target(tuple(Brick(*pose) for pose in case["poses"]))
        plan = structural_plan(target, robot=True, supply=supply)
        row["planned"] = True
        row["grips"] = plan.grips
    except ValueError as exc:
        row["reason"] = str(exc)
        return row
    finally:
        row["planning_s"] = round(perf_counter()-start, 3)
    trial = Assembly(plan.instructions(), target=target, supply=supply)
    trial.sim.paused = False
    start = perf_counter()
    try:
        for _ in trial.run():
            pass
        row["success"] = trial.phase == "verified"
    except (RuntimeError, ValueError) as exc:
        row["reason"] = str(exc)
    row.update(execution_s=round(perf_counter()-start, 3),
               simulated_s=round(trial.sim.data.time, 3),
               retries=sum(trial.recovery.attempts.values()))
    row["phase"] = trial.phase
    if (trial.completed == len(target.bricks) or
            (trial.phase == "retract" and trial.completed == len(target.bricks)-1)):
        result = inspect(trial)
        row.update(horizontal_mm=round(result.horizontal_mm, 5), degrees=round(result.degrees, 5))
    events = trial.recovery.events
    row["events"] = [dict(time=e.seconds, phase=e.phase, reason=e.detail, action=e.action)
                     for e in events]
    row["failed_grasps"] = sum(e.issue == Issue.GRASP for e in events)
    row["failed_insertions"] = sum(e.issue in (Issue.OVERLOAD, Issue.CONNECTION) for e in events)
    row["collisions"] = sum(e.issue == Issue.COLLISION for e in events)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dataset", choices=["development", "heldout"], default="development")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((ROOT / (args.dataset+".json")).read_text())
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.output.open("x") as f:
        for row in pool.map(evaluate, cases):
            print(json.dumps(row), file=f, flush=True)
            print(row["name"], row["success"], row["reason"], flush=True)
