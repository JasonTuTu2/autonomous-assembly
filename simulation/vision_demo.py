"""Render a settled editor build and recover its layout from two RGB frames."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from perception.camera import validate_pair
from perception.layout import PALETTE, recover
from simulation.camera_effects import Effects, perturb
from simulation.cameras import capture, settled_scene
from simulation.editor import NAMES
from simulation.target import plate_frame

SCENES = {
    "single": ((0, 0, 1),),
    "single-flat": ((0, 0, 0),),
    "touching": ((-2, 0, 0), (2, 0, 0)),
    "bridge": ((0, -2, 1), (0, 2, 1), (0, 0, 1)),
}
STRESS = {
    "noise": Effects(noise=3, exposure=.8),
    "lighting": Effects(noise=2, exposure=.85, light_gradient=.20, blur_px=.55,
                        white_balance=(1.06, .92, .86)),
    "calibration": Effects(radial=.05, focal_error=.01),
    "dropout": Effects(),
    "latency": Effects(latency_s=.2),
    "mount": Effects(mount_position_sigma_m=.0003, mount_angle_sigma_deg=.15),
    "skew": Effects(),
}


def build_scene(name, *, shared_workcell=False):
    editor, reference = settled_scene(SCENES[name], shared_workcell=shared_workcell)
    # Change only the appearance. Keep the original bodies and contacts.
    background = editor.model.geom_group == 0
    editor.model.geom_rgba[background, :3] = .24
    for color, index in enumerate(editor.placed):
        editor.model.geom_rgba[editor.visuals[index], :3] = .08 + .70 * PALETTE[color]
    return editor, reference


def pose_errors(editor, estimates):
    """Compare continuous RGB estimates with simulator poses after inference."""
    plate = plate_frame(editor.data)
    indices = tuple(editor.placed)
    for estimate in estimates:
        index = indices[estimate.color]
        body = editor.data.body(NAMES[index])
        position = plate[:3, :3].T @ (body.xpos - plate[:3, 3])
        measured = plate[:3, :3].T @ body.xmat.reshape(3, 3)
        angles = [Rotation.from_matrix(
            Rotation.from_euler("z", estimate.yaw + half_turn, degrees=True).as_matrix().T
            @ measured).magnitude() for half_turn in (0, 180)]
        yield 1000 * np.linalg.norm(estimate.position - position), np.rad2deg(min(angles))


def save_images(directory, frames):
    directory.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        camera = frame.camera
        header = f"P6\n{camera.width} {camera.height}\n255\n".encode("ascii")
        (directory / f"{camera.name}.ppm").write_bytes(header + frame.rgb.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="touching")
    parser.add_argument("--images", type=Path, help="Save both RGB views as PPM files")
    parser.add_argument("--stress", choices=STRESS, help="Apply a reproducible camera perturbation")
    args = parser.parse_args()
    editor, reference = build_scene(args.scene)
    frames = capture(editor)
    if args.stress:
        frames = perturb(frames, STRESS[args.stress], np.random.default_rng(42),
                         missing=("oblique",) if args.stress == "dropout" else (),
                         extra_delay={"oblique": .04} if args.stress == "skew" else None)
    if args.images is not None:
        save_images(args.images, frames)
    try:
        validate_pair(frames, now_s=editor.data.time)
        target, estimates = recover(frames)
    except ValueError as exc:
        parser.exit(1, f"Layout withheld: {exc}\n")
    print(target.dumps())
    if target != reference:
        parser.exit(1, "Recovered layout differs from the settled scene.\n")
    for estimate, (mm, degrees) in zip(estimates, pose_errors(editor, estimates), strict=True):
        print(f"Color {estimate.color}: {estimate.rms_pixels:.2f} px RMS, "
              f"{mm:.3f} mm and {degrees:.3f} deg before snapping")
    print("Recovered layout matches the settled scene.")


if __name__ == "__main__":
    main()
