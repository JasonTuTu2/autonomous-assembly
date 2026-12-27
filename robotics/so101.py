"""SO-101 joint readback and dry-run commands without a simulator."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from robotics.joint_io import JOINT_NAMES


RADIANS_PER_TICK = 2 * np.pi / 4096


def encoder_positions(bus):
    values = bus.sync_read("Present_Position", normalize=False)
    if values.keys() != set(JOINT_NAMES):
        raise RuntimeError("Incomplete SO-101 position readback")
    raw = np.array([values[name] for name in JOINT_NAMES], dtype=float)
    if not np.isfinite(raw).all() or not np.equal(raw, np.rint(raw)).all():
        raise RuntimeError("Invalid SO-101 position readback")
    return raw.astype(int)


@dataclass(frozen=True)
class JointCalibration:
    motor_id: int
    zero: int
    direction: int
    minimum: int
    maximum: int

    def __post_init__(self):
        if (any(type(value) is not int for value in vars(self).values())
                or not 1 <= self.motor_id <= 253 or self.direction not in (-1, 1)
                or not 0 <= self.minimum < self.maximum <= 4095
                or not self.minimum <= self.zero <= self.maximum):
            raise ValueError("Invalid SO-101 motor ID or measured non-wrapping joint calibration")


class SO101JointIO:
    """Translate a joint vector to calibrated raw STS3215 position registers."""

    def __init__(self, bus, calibration, *, allow_motion=False):
        if set(calibration) != set(JOINT_NAMES):
            raise ValueError("Calibration must name all six SO-101 joints")
        self.axes = tuple(calibration[name] for name in JOINT_NAMES)
        if len({joint.motor_id for joint in self.axes}) != len(JOINT_NAMES):
            raise ValueError("Duplicate SO-101 motor ID")
        self.bus = bus
        self.allow_motion = allow_motion
        self._targets = None

    @property
    def positions(self):
        raw = encoder_positions(self.bus)
        if any(not axis.minimum <= ticks <= axis.maximum for axis, ticks in zip(self.axes, raw, strict=True)):
            raise RuntimeError("SO-101 readback outside calibrated travel")
        return np.array([(ticks-axis.zero)*axis.direction*RADIANS_PER_TICK
                         for axis, ticks in zip(self.axes, raw, strict=True)])

    @property
    def targets(self):
        return self.positions if self._targets is None else self._targets.copy()

    def write_targets(self, targets):
        if not self.allow_motion:
            raise RuntimeError("SO-101 connection is read-only")
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (len(JOINT_NAMES),) or not np.isfinite(targets).all():
            raise ValueError("Expected six finite joint angles in radians")
        raw = [axis.zero + position*axis.direction/RADIANS_PER_TICK
               for axis, position in zip(self.axes, targets, strict=True)]
        if any(not axis.minimum <= ticks <= axis.maximum for axis, ticks in zip(self.axes, raw, strict=True)):
            raise ValueError("SO-101 command outside calibrated travel")
        if np.max(abs(targets-self.positions)) > .15:
            raise ValueError("SO-101 command is too far from measured position")
        self.bus.sync_write("Goal_Position", dict(zip(JOINT_NAMES, map(round, raw), strict=True)), normalize=False)
        self._targets = targets.copy()


def lerobot_bus(port, ids):
    if len(ids) != len(JOINT_NAMES) or len(set(ids)) != len(ids) or any(not 1 <= axis <= 253 for axis in ids):
        raise ValueError("Expected six distinct SO-101 motor IDs")
    try:
        from lerobot.motors import Motor, MotorNormMode
        try:
            from lerobot.motors import SerialMotorsBus as Bus
        except ImportError:
            from lerobot.motors.feetech import FeetechMotorsBus as Bus
    except ImportError as exc:
        raise RuntimeError("Install the optional LeRobot Feetech support for SO-101 serial readback") from exc
    motors = {name: Motor(axis, "sts3215", MotorNormMode.DEGREES)
              for name, axis in zip(JOINT_NAMES, ids, strict=True)}
    return Bus(port, motors)


class DryRunBus:
    """Echo commands as encoder feedback and retain the raw register writes."""

    def __init__(self, calibration):
        self.raw = {name: axis.zero for name, axis in calibration.items()}
        self.writes = []

    def sync_read(self, register, *, normalize):
        if register != "Present_Position" or normalize:
            raise ValueError("Expected raw position readback")
        return self.raw.copy()

    def sync_write(self, register, values, *, normalize):
        if register != "Goal_Position" or normalize:
            raise ValueError("Expected raw position commands")
        self.writes.append(values.copy())
        self.raw.update(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="Trace a small motion on a fake servo bus")
    modes.add_argument("--read-port", help="Read raw encoder counts or calibrated angles from a serial port")
    calibration_options = parser.add_mutually_exclusive_group()
    calibration_options.add_argument("--calibration", type=Path, help="Measured joint calibration JSON")
    calibration_options.add_argument("--motor-ids", type=int, nargs=6,
                                     help="Override the joint-order IDs 1–6 for raw readback")
    parser.add_argument("--output", type=Path, help="Write the readback or dry-run trace to a new JSON file")
    args = parser.parse_args()
    if args.dry_run and (args.calibration or args.motor_ids):
        parser.error("Real calibration options require --read-port")
    try:
        if args.dry_run:
            from robotics.controller import trajectory

            calibration = {name: JointCalibration(index, 2048, 1, 1024, 3072)
                           for index, name in enumerate(JOINT_NAMES, 1)}
            bus = DryRunBus(calibration)
            arm = SO101JointIO(bus, calibration, allow_motion=True)
            goal = np.deg2rad([3, -3, 2, 0, 0, 2])
            for command in trajectory(arm.positions, goal, .02, speed=.2):
                arm.write_targets(command)
            report = {"final_radians": dict(zip(JOINT_NAMES, arm.positions.tolist())), "writes": bus.writes}
        else:
            calibration = None
            if args.calibration:
                calibration = {name: JointCalibration(**row) for name, row in
                               json.loads(args.calibration.read_text(encoding="utf8")).items()}
                if set(calibration) != set(JOINT_NAMES):
                    raise ValueError("Calibration must name all six SO-101 joints")
            ids = ([calibration[name].motor_id for name in JOINT_NAMES] if calibration
                   else args.motor_ids or range(1, 7))
            bus = lerobot_bus(args.read_port, ids)
            bus.connect()
            try:
                if calibration:
                    arm = SO101JointIO(bus, calibration)
                    report = {"radians": dict(zip(JOINT_NAMES, arm.positions.tolist()))}
                else:
                    report = {"encoder_ticks": dict(zip(JOINT_NAMES, encoder_positions(bus).tolist()))}
            finally:
                bus.disconnect(disable_torque=False)
        if args.output:
            with args.output.open("x", encoding="utf8") as output:
                json.dump(report, output, indent=2)
        print(json.dumps({key: value for key, value in report.items() if key != "writes"}, indent=2))
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
