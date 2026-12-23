"""Audit recorded benchmark data without running the simulator."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def summarize(path):
    cases = json.loads((ROOT / "heldout.json").read_text())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(cases):
        raise ValueError("Incomplete run")
    for row, case in zip(rows, cases):
        if (any(row[k] != case[k] for k in ("name", "group", "supply"))
                or row["count"] != len(case["poses"])):
            raise ValueError("Run does not match frozen dataset")
    pos = [r for r in rows if r["group"] == "positive"]
    neg = [r for r in rows if r["group"] == "negative"]
    passed = [r for r in pos if r["success"]]
    report = {
        "planned": sum(r["planned"] for r in pos),
        "verified": len(passed),
        "attempted": len(pos),
        "rejected_controls": sum(not r["planned"] for r in neg),
        "controls": len(neg),
        "median_plan_s": median(r["planning_s"] for r in pos),
        "median_execution_s": median(r["execution_s"] for r in pos if r["planned"]),
        "median_simulated_s": median(r["simulated_s"] for r in pos if r["planned"]),
        "worst_pass_mm_xy": max((r["horizontal_mm"] for r in passed), default=None),
        "worst_pass_degrees": max((r["degrees"] for r in passed), default=None),
        "failures": {r["name"]: r["reason"] for r in pos if not r["success"]},
    }
    for key in ("failed_grasps", "failed_insertions", "collisions", "retries"):
        report[key] = sum(r[key] for r in pos)
    return report


if __name__ == "__main__":
    for name in ("first-run", "replay", "final"):
        print(name, json.dumps(summarize(ROOT / (name+".jsonl")), indent=2))
