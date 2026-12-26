"""Conservative support graph and deterministic search for 1-5 identical bricks."""
from dataclasses import dataclass

from planning.structure import Brick, Target


def dependencies(target: Target):
    """Map each brick to its lower neighbours and count shared stud positions."""
    graph = {}
    for brick in target.bricks:
        supports = {}
        for lower in target.bricks:
            if lower.layer+1 == brick.layer:
                common = brick.footprint & lower.footprint
                if common:
                    supports[lower] = len(common)
        if brick.layer and not supports:
            raise ValueError(f"Unsupported brick at ({brick.x}, {brick.y}), layer {brick.layer}")
        graph[brick] = supports
    return graph


def bottom_up(target):
    return tuple(sorted(target.bricks, key=lambda b: (b.layer, b.x, b.y, b.yaw)))


def enclosed_bricks(target, *, crosswise_only=False):
    """Identify bricks with a same-layer neighbor against each of two opposing faces."""
    result = set()
    footprints = {brick: brick.footprint for brick in target.bricks}
    for brick, footprint in footprints.items():
        neighbors = set().union(*(cells for other, cells in footprints.items()
                                  if other.layer == brick.layer and other != brick
                                  and (not crosswise_only or other.yaw != brick.yaw)))
        faces = {(dx, dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                 if any((x+dx, y+dy) in neighbors for x, y in footprint)}
        if any((dx, dy) in faces and (-dx, -dy) in faces for dx, dy in ((1, 0), (0, 1))):
            result.add(brick)
    return result


@dataclass(frozen=True)
class Plan:
    order: tuple[Brick, ...]
    tried: int
    rejected: int
    grips: tuple[str, ...] = ()

    def instructions(self):
        poses = [(b.x, b.y, b.layer, b.yaw) for b in self.order]
        if self.grips:
            return [(*pose, grip) for pose, grip in zip(poses, self.grips, strict=True)]
        return poses


def plan(target, check=None, *, priority=None):
    """check(prefix) returns a rejection reason, or None if the prefix is feasible."""
    graph = dependencies(target)
    candidates = bottom_up(target)
    if priority is not None:
        candidates = sorted(candidates, key=lambda b: (b.layer, priority(b)))
    tried = rejected = 0
    last = "no available placement"

    def search(prefix):
        nonlocal tried, rejected, last
        if len(prefix) == len(candidates):
            return prefix
        placed = set(prefix)
        for b in candidates:
            if b in placed or not graph[b].keys() <= placed:
                continue
            tried += 1
            branch = prefix + (b,)
            reason = check(branch) if check is not None else None
            if reason:
                rejected += 1
                last = reason
                continue
            result = search(branch)
            if result is not None:
                return result
        return None

    order = search(())
    if order is None:
        raise ValueError(f"No feasible sequence after {tried} checks. Last rejection: {last}")
    return Plan(order, tried, rejected)
