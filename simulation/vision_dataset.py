"""Generate paired RGB-D training data with exact visible brick annotations."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from planning.structure import PLATE_HALF, Target, cells
from simulation.cameras import CAMERAS, THIRD_VIEW, capture_labels, settled_scene
from simulation.editor import NAMES
from simulation.target import plate_frame

# Templates hold editor actions (x, y, quarter turn), bottom first.
# Keep transformed copies of each template in the same split.
TEMPLATES = {
    "development": {
        "single": ((0, 0, 0),),
        "adjacent": ((-2, 0, 0), (2, 0, 0)),
        "tower": ((0, 0, 1),) * 5,
    },
    "heldout": {
        "side-by-side": ((0, -1, 0), (0, 1, 0)),
        "bridge": ((0, -2, 1), (0, 2, 1), (0, 0, 1)),
        "cross": ((0, 0, 0), (0, 0, 1)),
        "step": ((0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 0, 0)),
    },
}
COLORS = np.array([[.76, .021, .014], [.03, .19, .72], [.74, .53, .025],
                   [.44, .055, .53], [.06, .51, .45]])
EXTRA_DEVELOPMENT = {
    "perpendicular-pair": ((0, -1, 0), (0, 2, 1)),
    "offset-stack": ((0, 0, 0), (1, 0, 0)),
    "three-across": ((0, -2, 0), (0, 0, 0), (0, 2, 0)),
    "split-stack": ((0, -2, 0), (0, 1, 0), (0, 1, 0)),
}
STACK_DEVELOPMENT = {
    "alternating-offset": ((0, 0, 0), (1, 0, 0), (1, 0, 0), (0, 0, 0)),
    "long-offset": ((-1, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)),
}
OCCLUSION_DEVELOPMENT = {
    "back-and-forth": ((0, 0, 0), (1, 0, 0), (0, 0, 0), (1, 0, 0)),
    "rotated-offset": ((0, 0, 0), (1, 0, 1), (1, 1, 1)),
    "five-level-offset": ((0, 0, 0), (0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 0, 0)),
}
FRESH_HOLDOUT = {
    "offset-cross": ((0, 0, 0), (1, 0, 1)),
    "staggered-ends": ((0, 0, 0), (-3, 1, 1), (3, -1, 1)),
    "offset-bridge": ((-2, 0, 0), (2, 0, 0), (1, 0, 0)),
    "offset-turn-tower": ((0, 0, 0), (1, 0, 0), (1, 0, 1)),
}


def variants(template):
    """Enumerate legal in-plane rotations and translations of one layout."""
    rotated = template
    layouts = {}
    for _ in range(4):
        for dx in range(-PLATE_HALF, PLATE_HALF+1):
            for dy in range(-PLATE_HALF, PLATE_HALF+1):
                shifted = tuple((x+dx, y+dy, turn) for x, y, turn in rotated)
                if all(-PLATE_HALF <= v < PLATE_HALF for x, y, turn in shifted
                       for cell in cells(x, y, turn) for v in cell):
                    # A half turn can swap equivalent supports in the action order.
                    layouts.setdefault(tuple(sorted(shifted)), shifted)
        rotated = tuple((-y, x, 1-turn) for x, y, turn in rotated)
    return [layouts[key] for key in sorted(layouts)]


def appearance(editor, rng, *, same_color):
    """Vary render properties without touching contacts or mass."""
    model = editor.model
    model.geom_rgba[model.geom_group == 0, :3] = rng.uniform(.12, .35, (1, 3))
    count = len(editor.placed)
    if same_color:
        color_indices = np.full(count, rng.integers(len(COLORS)))
    else:
        color_indices = rng.choice(len(COLORS), count, replace=False)
    for index, color in zip(editor.placed, color_indices, strict=True):
        model.geom_rgba[editor.visuals[index], :3] = COLORS[color]
    light_position = rng.uniform([-.12, -.15, .18], [.12, .02, .30])
    model.light_pos[0] = light_position
    model.light_dir[0] = -light_position / np.linalg.norm(light_position)
    model.light_diffuse[0] = rng.uniform(.45, .85)
    mujoco.mj_forward(model, editor.data)


def annotations(editor, *, third=False):
    """Store frontmost instance IDs, matching boxes, calibration and poses."""
    frames, labels = capture_labels(editor, names=(*CAMERAS, THIRD_VIEW) if third else CAMERAS)
    model, data = editor.model, editor.data
    geom_instances = np.zeros(model.ngeom, dtype=np.uint8)
    plate_from_world = np.linalg.inv(plate_frame(data))
    poses = []
    for instance, index in enumerate(editor.placed, start=1):
        geom_instances[editor.visuals[index]] = instance
        body = data.body(NAMES[index])
        world_from_brick = np.eye(4)
        world_from_brick[:3, :3] = body.xmat.reshape(3, 3)
        world_from_brick[:3, 3] = body.xpos
        poses.append(plate_from_world @ world_from_brick)

    masks, boxes = [], []
    for _, segmentation in labels:
        obj_id, obj_type = np.moveaxis(segmentation, -1, 0)
        geoms = (obj_type == mujoco.mjtObj.mjOBJ_GEOM) & (obj_id >= 0)
        mask = np.zeros(obj_id.shape, dtype=np.uint8)
        mask[geoms] = geom_instances[obj_id[geoms]]
        view_boxes = np.full((len(poses), 4), -1, dtype=np.int32)
        for instance in range(1, len(poses)+1):
            rows, cols = np.where(mask == instance)
            if rows.size:
                view_boxes[instance-1] = cols.min(), rows.min(), cols.max()+1, rows.max()+1
        masks.append(mask)
        boxes.append(view_boxes)

    return dict(
        rgb=np.stack([frame.rgb for frame in frames]),
        depth_m=np.stack([depth for depth, _ in labels]),
        instance_ids=np.stack(masks),
        boxes_xyxy=np.stack(boxes),
        plate_from_brick=np.stack(poses),
        camera_names=np.array([frame.camera.name for frame in frames]),
        camera_center_m=np.stack([frame.camera.center for frame in frames]),
        camera_axes_in_plate=np.stack([frame.camera.axes for frame in frames]),
        focal_px=np.array([frame.camera.focal for frame in frames]),
    )


def generate(output, *, seed, per_template, expanded=False, third=False, stacks=False,
             occlusion=False, holdout_only=False, exclude=()):
    if per_template < 1:
        raise ValueError("Samples per template must be positive")
    splits = TEMPLATES
    if expanded:
        splits = {**splits, "development": {**splits["development"], **EXTRA_DEVELOPMENT}}
    curricula = {**(STACK_DEVELOPMENT if stacks else {}),
                 **(OCCLUSION_DEVELOPMENT if occlusion else {})}
    if curricula:
        splits = {**splits, "development": {**splits["development"], **curricula}}
    if holdout_only:
        splits = {"heldout": FRESH_HOLDOUT}
    seen = set(exclude)
    layouts = {name: variants(template) for templates in splits.values()
               for name, template in templates.items()}
    if per_template > min(map(len, layouts.values())):
        raise ValueError("Too many samples for a template without repeating layouts")
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    count = 0
    for split, templates in splits.items():
        directory = output / split
        directory.mkdir()
        for name in templates:
            curriculum = name in curricula
            selections = (rng.permutation(len(layouts[name])) if curriculum or exclude else
                          rng.choice(len(layouts[name]), per_template, replace=False))
            i = 0
            for selection in selections:
                try:
                    editor, target = settled_scene(layouts[name][selection], third=third)
                except ValueError:
                    if not (curriculum or holdout_only):
                        raise
                    continue
                if target in seen:
                    continue
                if exclude:
                    seen.add(target)
                same_color = i % 2 == 0
                appearance(editor, rng, same_color=same_color)
                np.savez_compressed(directory / f"{name}-{i:03d}.npz",
                                    schema_version=1, seed=seed, split=split,
                                    template=name, same_color=same_color,
                                    target_json=target.dumps(), **annotations(editor, third=third))
                count += 1
                i += 1
                if i == per_template:
                    break
            if i < per_template:
                raise ValueError(f"Only {i} physically settled variants for {name}")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-template", type=int, default=2)
    parser.add_argument("--expanded", action="store_true", help="Add development-only touching and stacked layouts")
    parser.add_argument("--third-view", action="store_true")
    parser.add_argument("--stack-curriculum", action="store_true",
                        help="Include additional development-only offset stacks")
    parser.add_argument("--occlusion-curriculum", action="store_true",
                        help="Include development-only multi-level occlusion scenes")
    parser.add_argument("--holdout-only", action="store_true",
                        help="Generate only the separate four-family evaluation set")
    parser.add_argument("--exclude-layouts", type=Path, action="append", default=[],
                        help="Exclude exact targets found in NPZ files below this directory")
    args = parser.parse_args()
    try:
        excluded = set()
        for folder in args.exclude_layouts:
            paths = sorted(folder.rglob("*.npz"))
            if not paths:
                raise ValueError(f"No NPZ files to exclude in {folder}")
            for path in paths:
                with np.load(path, allow_pickle=False) as previous:
                    excluded.add(Target.loads(str(previous["target_json"])))
        count = generate(args.output, seed=args.seed, per_template=args.per_template,
                         expanded=args.expanded, third=args.third_view, stacks=args.stack_curriculum,
                         occlusion=args.occlusion_curriculum, holdout_only=args.holdout_only,
                         exclude=excluded)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {count} paired scenes to {args.output}")


if __name__ == "__main__":
    main()
