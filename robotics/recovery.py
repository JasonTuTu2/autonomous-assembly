"""Failure classification and retry limits for the simulated SO-101."""
from dataclasses import dataclass
from enum import Enum
import json

import numpy as np


class Issue(str, Enum):
    GRASP = "missed grasp"
    DROP = "dropped brick"
    ALIGN = "alignment"
    CONNECTION = "failed connection"
    COLLISION = "unexpected contact"
    OVERLOAD = "insertion overload"
    DISTURBED = "structure disturbed"
    SUPPLY = "unavailable brick"
    VISION = "visual verification failed"
    MOTION = "motion rejected"
    TIMEOUT = "timeout"
    INVALID = "invalid physics state"
    CANCEL = "operator stop"


class Fault(RuntimeError):
    def __init__(self, issue, detail):
        super().__init__(f"{issue.value}: {detail}")
        self.issue = issue
        self.detail = detail


class RetryLimit(Fault):
    pass


@dataclass(frozen=True)
class Event:
    seconds: float
    brick: int
    phase: str
    issue: Issue
    action: str
    detail: str


class Recovery:
    """Counters survive successful retries and reset only on explicit scene reset."""
    def __init__(self):
        self.events = []
        self.attempts = {}
        self.terminal = False
        self.log_events = True
        self.retry_baseline = {}
        self.checkpoint = None

    def record(self, trial, fault, action):
        event = Event(round(trial.sim.data.time, 4), min(trial.completed+1, len(trial.names)), trial.phase,
                      fault.issue, action, str(fault))
        self.events.append(event)
        if self.log_events:
            print(f"{event.seconds:.3f}s brick {event.brick} {event.phase} | "
                  f"{event.detail} | {action}", flush=True)

    def retry(self, trial, fault, action, *, stage=None, limit=None):
        brick = trial.names[min(trial.completed, len(trial.names)-1)]
        if fault.issue not in (Issue.GRASP, Issue.DROP, Issue.ALIGN, Issue.CONNECTION,
                               Issue.COLLISION, Issue.DISTURBED):
            raise fault
        key = (brick, stage) if stage is not None else brick
        if limit is None:
            limit = 1 if stage else 2
        used = self.attempts.get(key, 0) - self.retry_baseline.get(key, 0)
        attempts = self.attempts.keys()
        if trial.adaptive_recovery:
            # A verified earlier placement cannot consume the current brick's budget.
            attempts = (attempt for attempt in attempts
                        if attempt == brick or (isinstance(attempt, tuple) and attempt[0] == brick))
        total = sum(self.attempts[attempt]-self.retry_baseline.get(attempt, 0) for attempt in attempts)
        if used >= limit or total >= 4:
            raise RetryLimit(fault.issue, f"Retry limit reached. {fault}")
        self.attempts[key] = self.attempts.get(key, 0)+1
        self.record(trial, fault, action)

    def pause(self, trial, fault, prefix):
        self.checkpoint = dict(
            fault=str(fault), phase=trial.phase, time_s=trial.sim.data.time,
            verified_prefix=[list(map(int, row)) for row in trial.instructions[:prefix]],
            remaining=[list(map(int, row)) for row in trial.instructions[prefix:]],
            connected=None if trial.visual_seating is not None else sum(
                trial.links.connected(trial.plate, trial.sim.model.body(name).id) for name in trial.names),
        )
        if trial.checkpoint_path is not None:
            try:
                trial.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = trial.checkpoint_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(self.checkpoint, indent=2)+"\n", encoding="utf8")
                temporary.replace(trial.checkpoint_path)
            except OSError as exc:
                print(f"Could not save the recovery checkpoint: {exc}", flush=True)
        self.record(trial, fault, "pause with the replica preserved")

    def halt(self, trial, fault):
        if self.terminal:
            return
        self.terminal = True
        trial.sim.paused = True
        trial.robot.gripping = False
        if np.isfinite(trial.robot.positions).all():
            trial.robot.stop(str(fault))
        else:
            trial.robot.busy = False
            trial.robot.error = str(fault)
        self.record(trial, fault, "halt")


def check_supply(trial):
    """A re-pick needs an upright, settled brick on the clear supply side."""
    d = trial.sim.data
    part = d.body(trial.active)
    x, y, z = part.xpos
    rot = part.xmat.reshape(3, 3)
    on_bench = .14 <= x <= .26 and .025 <= y <= .115
    # Also admit fallen bricks fully clear of the build plate.
    on_bench |= .13 <= x <= .29 and -.15 <= y < .025 and (
        x <= .145 or x >= .275 or y <= -.125)
    if not (on_bench and abs(z) < .0003):
        raise Fault(Issue.SUPPLY, "Outside the pickup area or off the table")
    if rot[2, 2] < .99985:
        raise Fault(Issue.SUPPLY, "Tipped supply")
    if np.linalg.norm(part.cvel) > .02:
        raise Fault(Issue.SUPPLY, "Supply still moving")
    for other in trial.stock_parts - {trial.active}:
        dx, dy = abs(d.body(other).xpos[:2]-part.xpos[:2])
        if dx < .041 and dy < .035:
            raise Fault(Issue.SUPPLY, "Insufficient jaw clearance for pickup")
    if any(trial.active in trial.links.pairs[k] for k in trial.links.held):
        raise Fault(Issue.SUPPLY, "Brick already connected")
    return part.xpos[:2].copy()
