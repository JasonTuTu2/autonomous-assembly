"""Check structural plans in a separate physics scene before offering a handoff."""
from time import perf_counter
from dataclasses import replace

from planning.sequence import dependencies, enclosed_bricks, plan
from planning.structure import PLATE_HALF, Target
from simulation.editor import Editor, SAVE
from simulation.target import extract

TARGET_FILE = SAVE.with_name("phase3.json")


class StabilityCheck:
    """Grow one isolated trial. Rebuild from scratch when DFS changes branches."""
    def __init__(self):
        self.trial = Editor()
        self.prefix = ()

    def __call__(self, prefix):
        if self.prefix != prefix[:-1]:
            self.trial.reset()
            self.prefix = ()
        try:
            for brick in prefix[len(self.prefix):]:
                self.trial.add()
                self.trial.move(brick.x, brick.y, brick.yaw//90)
                self.trial.release()
                # Require the new brick and every earlier brick to remain seated.
                snapshot = extract(self.trial, require_connections=True)
                self.prefix += (brick,)
                if snapshot.target != Target(self.prefix):
                    raise ValueError("Settled geometry changed")
        except ValueError as exc:
            self.trial.reset()
            self.prefix = ()
            return f"Placement {len(prefix)} failed its stability check. {exc}"
        return None


def structural_plan(target, *, robot=False, supply=None, prefer_open_slots=False):
    start = perf_counter()
    graph = dependencies(target)
    stable = StabilityCheck()
    if robot:
        from robotics.access import AccessCheck
        from robotics.assembly import SUPPLY
        access = AccessCheck(len(target.bricks), SUPPLY if supply is None else supply)
        locations = {(b.x, b.y, b.layer, b.yaw) for b in target.bricks}
        enclosed = enclosed_bricks(target, crosswise_only=not prefer_open_slots)

        def priority(brick):
            # Visual alignment needs room to correct the held brick before descending.
            # The access check can still reject a center-first route and try another order.
            side_order = (brick not in enclosed) if prefer_open_slots else (brick in enclosed)
            return side_order, access.priority(brick, locations)

        result = plan(target, lambda prefix: access(prefix) or stable(prefix),
                      priority=priority)
        result = replace(result, grips=access.selected(result.order))
    else:
        result = plan(target, stable)
    elapsed = perf_counter()-start
    ids = {b: i for i, b in enumerate(result.order, 1)}
    label = "Robot plan" if robot else "Structural plan"
    print(f"{label} in {elapsed:.2f} s ({result.tried} checks, {result.rejected} rejected)")
    for b in result.order:
        support = ", ".join(f"#{ids[s]} ({n} studs)" for s, n in graph[b].items())
        grip = f"  grip={result.grips[ids[b]-1]}" if result.grips else ""
        print(f"  #{ids[b]}  x={b.x}  y={b.y}  layer={b.layer}  yaw={b.yaw}  "
              f"supported by {support or 'plate'}{grip}")
    return result


def from_editor(editor, execute=False, path=TARGET_FILE, *, include_target=False):
    snapshot = extract(editor)
    if execute:
        from robotics.assembly import SUPPLY
        if len(snapshot.target.bricks) > len(SUPPLY):
            raise ValueError(f"Robot has {len(SUPPLY)} supply bricks. Use 5 for a structural plan.")
        if any(not b.fits(PLATE_HALF) for b in snapshot.target.bricks):
            raise ValueError("Robot requires the central 8x8 studs. Use 5 to preview.")
    result = structural_plan(snapshot.target, robot=execute)
    if execute:
        if include_target:
            return result.instructions(), snapshot.target
        return result.instructions()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(snapshot.target.dumps(), encoding="utf8")
    temp.replace(path)
    editor.message = f"{len(result.order)} steps | {path.name} saved | See terminal for order"
