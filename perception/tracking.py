"""Track continuous brick observations across fresh, unordered captures."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.layout import Estimate

@dataclass(frozen=True)
class Track:
    id: int
    pose: Estimate
    seen_s: float
    speed_m_s: float | None


class PoseTracker:
    def __init__(self, *, gate_m=.018, expiry_s=.3, track_colors=False):
        self.gate_m = gate_m
        self.expiry_s = expiry_s
        self.track_colors = track_colors
        self.last_s = -np.inf
        self.next_id = 0
        self.tracks = {}

    def update(self, observations, captured_s):
        if not np.isfinite(captured_s) or captured_s <= self.last_s:
            raise ValueError("Tracking requires a fresh frame")
        self.last_s = captured_s
        live = [track for track in self.tracks.values()
                if captured_s-track.seen_s <= self.expiry_s]
        if live and observations:
            positions = np.array([pose.position for pose in observations])
            previous = np.array([track.pose.position for track in live])
            costs = np.linalg.norm(previous[:, None] - positions, axis=2)
            if self.track_colors:
                old_colors = np.array([track.pose.color for track in live])
                new_colors = np.array([pose.color for pose in observations])
                costs[old_colors[:, None] != new_colors] = np.inf
            rows, cols = linear_sum_assignment(np.where(costs <= self.gate_m, costs, 1e6))
            matches = {col: (live[row], costs[row, col]) for row, col in zip(rows, cols)
                       if costs[row, col] <= self.gate_m}
        else:
            matches = {}
        current = []
        for i, pose in enumerate(observations):
            if i in matches:
                old, distance = matches[i]
                current.append(Track(old.id, pose, captured_s, distance/(captured_s-old.seen_s)))
            else:
                current.append(Track(self.next_id, pose, captured_s, None))
                self.next_id += 1
        self.tracks = {track.id: track for track in live}
        self.tracks.update({track.id: track for track in current})
        return tuple(current)
