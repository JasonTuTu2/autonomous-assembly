"""Screen grip alternatives by executing them in separate MuJoCo workcells."""
from itertools import combinations

from robotics.access import AccessCheck
from robotics.assembly import Assembly
from robotics.recovery import Fault


class RehearsalRejected(ValueError):
    """The planned sequence and its failure are available for a viewer replay."""

    def __init__(self, message, planned_failure):
        super().__init__(message)
        self.planned_failure = planned_failure


def rehearsal(target, order, rows, *, max_attempts=8, execute=None):
    """Return an exact grip sequence that verified in simulation."""
    nominal = tuple(row[4] for row in rows)
    access = AccessCheck(len(rows))
    failures = []
    planned_failure = ""
    # Width and length are the two existing grip options. Try smaller
    # deviations from the planner's sequence first.
    for count in range(len(rows)+1):
        for changed in combinations(range(len(rows)), count):
            grips = tuple(("length" if grip == "width" else "width") if i in changed else grip
                          for i, grip in enumerate(nominal))
            if len(failures) >= max_attempts:
                raise RehearsalRejected(
                    f"No verified rehearsal in {max_attempts} attempts. {failures[-1]}",
                    planned_failure)
            if changed:
                previous = access.routes[()][0]
                try:
                    for i, grip in enumerate(grips, start=1):
                        previous = access.screen(order[:i], grip, previous)
                except ValueError as exc:
                    failures.append(f"{', '.join(grips)}: {exc}")
                    print(f"Rehearsal rejected: {failures[-1]}", flush=True)
                    continue
            instructions = tuple((*row[:4], grip) for row, grip in zip(rows, grips, strict=True))
            trial = None
            try:
                if execute is None:
                    trial = Assembly(instructions, target=target)
                    trial.sim.paused = False
                    for _ in trial.run():
                        pass
                else:
                    trial = execute(instructions)
            except Fault as exc:
                if not changed:
                    planned_failure = str(exc)
                    if trial is not None:
                        planned_failure = f"{trial.phase}: {exc}"
                        if trial.completed < len(rows):
                            planned_failure = f"Brick {trial.completed + 1}, {planned_failure}"
                failures.append(f"{', '.join(grips)}: {exc}")
                print(f"Rehearsal rejected: {failures[-1]}", flush=True)
            else:
                print(f"Rehearsal verified: {', '.join(grips)} at {trial.error_mm:.3f} mm, "
                      f"{trial.angle_deg:.3f} deg and {trial.peak_press:.2f} N", flush=True)
                return instructions
    raise RehearsalRejected(f"No grip sequence verified in rehearsal. {failures[-1]}",
                            planned_failure)
