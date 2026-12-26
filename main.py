"""Build, plan and simulate LEGO structures with the SO-101."""
import argparse
from queue import SimpleQueue
from time import perf_counter, sleep

import mujoco.viewer
import numpy as np

from robotics.block import BlockTrial
from robotics.controller import Controller
from simulation.environment import Simulation

INCREASE_KEYS = "12345"
DECREASE_KEYS = "67890"
JOG_KEYS = INCREASE_KEYS + DECREASE_KEYS


def restore_jog_visibility(viewer, key, groups):
    # MuJoCo also handles digits 0–5 as geometry visibility toggles.
    if ord("0") <= key <= ord("5"):
        index = key - ord("0")
        viewer.opt.geomgroup[index] = groups[index]


def manual_command(robot, key):
    # Accumulate taps against the destination, even before the next physics tick.
    goal = robot.goal.copy() if robot.busy else robot.sim.data.ctrl.copy()
    if key == ord("H"):
        robot.home()
        joint = 0
    elif key == ord("G"):
        goal[5] = 0 if goal[5] > .3 else .6
        robot.move(goal)
        joint = 5
    elif key in map(ord, JOG_KEYS):
        index = JOG_KEYS.index(chr(key))
        joint = index % 5
        goal[joint] += np.deg2rad(5 if index < 5 else -5)
        robot.move(goal)
    else:
        return None
    robot.sim.paused = False
    return joint


def main():
    from robotics.assembly import Assembly, SEQUENCES

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--block", action="store_true", help="Run a free block transfer")
    modes.add_argument("--bricks", action="store_true", help="Inspect and test two free bricks")
    modes.add_argument("--editor", action="store_true", help="Build a manual LEGO target")
    modes.add_argument("--plan", nargs="?", const="builds/phase3.json", metavar="FILE",
                       help="Check an unordered Phase 3 target without opening the viewer")
    modes.add_argument("--check", nargs="?", const="builds/phase3.json", metavar="FILE",
                       help="Check structural stability and sampled robot paths")
    modes.add_argument("--grip-demo", action="store_true", help="Plan two adjacent bricks using both grips")
    modes.add_argument("--assembly", choices=SEQUENCES, help="Run supplied LEGO instructions")
    modes.add_argument("--build-target", metavar="FILE", help="Build a recovered grid target in the viewer")
    modes.add_argument("--drop-demo", action="store_true", help="Force a drop during the first lift")
    modes.add_argument("--spin-demo", action="store_true", help="Spin a falling brick during pickup")
    modes.add_argument("--obstacle-demo", action="store_true", help="Route around a fixed post")
    modes.add_argument("--collapse-demo", action="store_true", help="Resume from a scattered tower checkpoint")
    parser.add_argument("--grips", nargs="+", choices=("width", "length"),
                        help="Screen these grips in the planned order for --build-target")
    parser.add_argument("--autoplay", action="store_true",
                        help="Start a recovered target build immediately at 4x playback")
    parser.add_argument("--rehearse", action="store_true",
                        help="Verify a grip sequence in a separate simulation before building")
    args = parser.parse_args()
    if args.grips and not args.build_target:
        parser.error("--grips requires --build-target")
    if args.autoplay and not args.build_target:
        parser.error("--autoplay requires --build-target")
    if args.rehearse and (not args.build_target or args.grips):
        parser.error("--rehearse requires --build-target and selects the grips itself")
    if args.plan is not None or args.check is not None:
        from pathlib import Path
        from planning.structure import Target
        from simulation.planning import structural_plan
        try:
            path = Path(args.check if args.check is not None else args.plan)
            structural_plan(Target.loads(path.read_text(encoding="utf8")),
                            robot=args.check is not None)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return
    from simulation.gap_camera_concept import wrist_face_camera_specs

    wrist_cameras = wrist_face_camera_specs()
    assembly = None
    rehearsal_failure = ""
    if args.build_target:
        from pathlib import Path
        from planning.structure import Target
        from robotics.access import AccessCheck
        from simulation.planning import structural_plan

        try:
            target = Target.loads(Path(args.build_target).read_text(encoding="utf8"))
            plan = structural_plan(target, robot=True)
            rows = plan.instructions()
            if args.rehearse:
                from simulation.rehearsal import RehearsalRejected, rehearsal
                try:
                    rows = rehearsal(target, plan.order, rows)
                except RehearsalRejected as exc:
                    rehearsal_failure = exc.planned_failure
                    print(exc, flush=True)
                    print("Opening paused simulation replay of the failed plan. Press P to replay.",
                          flush=True)
            if args.grips:
                if len(args.grips) != len(rows):
                    raise ValueError("Specify one grip per planned placement")
                access = AccessCheck(len(rows))
                previous = access.routes[()][0]
                for i, grip in enumerate(args.grips, start=1):
                    previous = access.screen(plan.order[:i], grip, previous)
                rows = tuple((*row[:4], grip) for row, grip in zip(rows, args.grips, strict=True))
                print("Screened requested grips:", ", ".join(args.grips), flush=True)
            assembly = Assembly(rows, target=target, cameras=wrist_cameras)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif args.grip_demo:
        from planning.structure import Brick, Target
        from simulation.planning import structural_plan
        target = Target((Brick(-1, 0, 0, 90), Brick(1, 0, 0, 90)))
        plan = structural_plan(target, robot=True)
        assembly = Assembly(plan.instructions(), target=target, cameras=wrist_cameras)
    elif args.editor:
        from simulation.editor import run_editor
        instructions = run_editor()
        if instructions is None:
            return
        if isinstance(instructions, tuple):
            rows, target = instructions
            assembly = Assembly(rows, target=target, cameras=wrist_cameras)
        else:
            assembly = Assembly(instructions, cameras=wrist_cameras)
    elif args.drop_demo or args.spin_demo:
        from simulation.drop_demo import drop_demo
        assembly = Assembly()
    elif args.obstacle_demo:
        from simulation.repair_demo import obstacle_scene
        assembly = obstacle_scene()
    elif args.collapse_demo:
        from simulation.repair_demo import tower_scene, scattered_checkpoint
        assembly = tower_scene()
    elif args.assembly:
        assembly = Assembly(SEQUENCES[args.assembly], cameras=wrist_cameras)
    if args.bricks:
        from simulation.brick_lab import run_lab
        return run_lab()
    trial = BlockTrial() if args.block else assembly
    sim = trial.sim if trial else Simulation()
    robot = trial.robot if trial else Controller(sim)

    def start_trial():
        if args.drop_demo or args.spin_demo:
            return drop_demo(trial, spin=args.spin_demo)
        if args.collapse_demo:
            scattered_checkpoint(trial)
        return trial.run()

    sequence = start_trial() if trial else None
    keys = SimpleQueue()
    selected = None
    notice = ""
    autoplay = args.autoplay and not rehearsal_failure
    if autoplay:
        sim.paused = False
    print(f"{'Running' if autoplay else 'Paused'}. P run/pause | R reset | X stop", flush=True)
    playback = 4 if autoplay else 1
    if assembly:
        print("9 toggles build playback between 1x and 4x", flush=True)
    if not trial:
        print(f"{INCREASE_KEYS} +5° | {DECREASE_KEYS} -5° | G toggle jaw | H home", flush=True)
    with mujoco.viewer.launch_passive(
        sim.model, sim.data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.18, 0, .12]
            viewer.cam.distance = .78
            viewer.cam.azimuth = 105
            viewer.cam.elevation = -26
            if assembly:
                viewer.cam.lookat[:] = [.19, -.01, .06]
                viewer.cam.distance = .53
                viewer.cam.elevation = -42
            viewer.opt.geomgroup[3] = 0
            groups = viewer.opt.geomgroup.copy()
        deadline = perf_counter()
        while viewer.is_running():
            with viewer.lock():
                while not keys.empty():
                    key = keys.get()
                    if assembly and assembly.recovery.terminal and key != ord("R"):
                        continue
                    if key == ord("P"):
                        sim.paused = not sim.paused
                        print("Paused" if sim.paused else "Running", flush=True)
                    elif assembly and key == ord("9"):
                        playback = 4 if playback == 1 else 1
                        print(f"Build playback {playback}x", flush=True)
                    elif key == ord("R"):
                        playback = 1
                        selected, notice = None, ""
                        if trial:
                            trial.reset()
                            sequence = start_trial()
                        else:
                            sim.reset()
                            robot.stop()
                        print("Reset and paused", flush=True)
                    elif key == ord("X"):
                        selected, notice = None, "Holding position"
                        if assembly:
                            from robotics.recovery import Fault, Issue
                            assembly.recovery.halt(assembly, Fault(Issue.CANCEL, "Cancelled"))
                            notice = "Cancelled | R reset"
                        else:
                            robot.stop()
                        sequence = None
                        print("Holding current position", flush=True)
                    elif not trial:
                        restore_jog_visibility(viewer, key, groups)
                        try:
                            joint = manual_command(robot, key)
                            if joint is not None:
                                selected, notice = joint, ""
                        except ValueError as exc:
                            notice = str(exc)
                            print("Rejected", exc, flush=True)
                # Batch more control/physics steps per frame, keeping the
                # original frame period, timestep and simulated deadlines.
                for _ in range(16 * playback):
                    if sim.paused:
                        break
                    if sequence is None:
                        robot.update(contact_check=assembly.unexpected if assembly else None)
                        sim.step()
                        if assembly:
                            assembly.links.update(sim.data)
                        if robot.error:
                            print(robot.error, flush=True)
                            notice = f"{robot.error} | R reset"
                            sim.paused = True
                            break
                    else:
                        phase = trial.phase
                        try:
                            next(sequence)
                            if phase != trial.phase:
                                print(trial.phase, flush=True)
                        except StopIteration:
                            notice = f"Verified | max error {trial.error_mm:.2f} mm | R reset"
                            print(f"Verified. Error {trial.error_mm:.2f} mm. R to reset.", flush=True)
                            if assembly:
                                print(f"Peak vertical contact {assembly.peak_press:.2f} N", flush=True)
                            sequence = None
                        except (RuntimeError, ValueError) as exc:
                            if not assembly:
                                robot.stop()
                            sim.paused = True
                            notice = f"{trial.phase} stopped | {exc} | R reset"
                            print(f"Stopped during {trial.phase}. {exc}. R to reset.", flush=True)
                            sequence = None
            state = "PAUSED" if sim.paused else "RUNNING"
            if assembly:
                state += f"  {playback}x [9 speed]"
                grip = assembly.grips[min(assembly.completed, len(assembly.grips)-1)]
                detail = notice or (f"{assembly.completed}/{len(assembly.names)}  {assembly.phase}  {grip} grip"
                                    f"  |  Peak {assembly.peak_press:.2f} N  |  P run/pause  R reset")
                if assembly.recovery.events and not assembly.recovery.terminal:
                    last = assembly.recovery.events[-1]
                    detail += f"\nRetries {sum(assembly.recovery.attempts.values())} | {last.action}"
                if rehearsal_failure:
                    detail += f"\nFailed rehearsal replay | {rehearsal_failure}"
            elif trial:
                detail = "Block demo | P run/pause | Manual keys disabled"
            else:
                detail = "1-5 increase | 6-0 decrease | P pause | R reset"
                if selected is not None:
                    label = sim.model.joint(selected).name.replace("_", " ")
                    actual = np.rad2deg(robot.positions[selected])
                    target = np.rad2deg(robot.goal[selected])
                    detail = f"{label}   {actual:+.1f} deg   target {target:+.1f} deg"
                detail = robot.error or notice or detail
            viewer.set_texts((None, None, f"{state}   {detail}", ""))
            viewer.sync()
            deadline = max(deadline + 16 * sim.model.opt.timestep, perf_counter())
            sleep(max(0, deadline - perf_counter()))


if __name__ == "__main__":
    main()
