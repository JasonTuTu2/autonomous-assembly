"""Failure classification and retry limits for the simulated SO-101."""
from dataclasses import dataclass
from enum import Enum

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

    def record(self, trial, fault, action):
        event = Event(round(trial.sim.data.time, 4), min(trial.completed+1, len(trial.names)), trial.phase,
                      fault.issue, action, str(fault))
        self.events.append(event)
        if self.log_events:
            print(f"{event.seconds:.3f}s brick {event.brick} {event.phase} | "
                  f"{event.detail} | {action}", flush=True)

    def retry(self, trial, fault, action, *, stage=None):
        key = trial.names[min(trial.completed, len(trial.names)-1)]
        if fault.issue not in (Issue.GRASP, Issue.DROP, Issue.ALIGN, Issue.CONNECTION,
                               Issue.COLLISION, Issue.DISTURBED):
            raise fault
        if stage is not None:
            key = (key, stage)
        if self.attempts.get(key, 0) >= (1 if stage else 2) or sum(self.attempts.values()) >= 4:
            raise Fault(fault.issue, f"Retry limit reached. {fault}")
        self.attempts[key] = self.attempts.get(key, 0)+1
        self.record(trial, fault, action)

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
    for other in trial.parts - {trial.active}:
        dx, dy = abs(d.body(other).xpos[:2]-part.xpos[:2])
        if dx < .041 and dy < .035:
            raise Fault(Issue.SUPPLY, "Insufficient jaw clearance for pickup")
    if any(trial.active in trial.links.pairs[k] for k in trial.links.held):
        raise Fault(Issue.SUPPLY, "Brick already connected")
    return part.xpos[:2].copy()
