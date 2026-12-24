import numpy as np
import pytest

from planning.structure import Brick, HEIGHT, Target
from perception.camera import Camera
from simulation.vision_dataset import generate


def test_export_pairs_masks_poses_and_split(tmp_path):
    output = tmp_path / "dataset"
    assert generate(output, seed=42, per_template=1) == 7
    split_targets = {}
    for split in ("development", "heldout"):
        targets = set()
        for path in (output / split).glob("*.npz"):
            with np.load(path, allow_pickle=False) as sample:
                target = Target.loads(str(sample["target_json"]))
                targets.add(target)
                assert str(sample["split"]) == split
                assert sample["same_color"]
                assert sample["camera_names"].tolist() == ["overhead", "oblique"]
                masks = sample["instance_ids"]
                assert sample["rgb"].shape == (*masks.shape, 3)
                depth = sample["depth_m"]
                assert depth.shape == masks.shape
                assert np.isfinite(depth).all() and np.all(depth > 0)
                poses = sample["plate_from_brick"]
                assert Target(tuple(Brick.measure(pose, np.eye(4)) for pose in poses)) == target
                visible_ids = set(np.unique(masks)) - {0}
                assert visible_ids <= set(range(1, len(poses)+1))
                for mask, boxes in zip(masks, sample["boxes_xyxy"], strict=True):
                    for instance, box in enumerate(boxes, start=1):
                        rows, cols = np.where(mask == instance)
                        expected = ([cols.min(), rows.min(), cols.max()+1, rows.max()+1]
                                    if rows.size else [-1]*4)
                        assert box.tolist() == expected
                if path.stem.startswith("single"):
                    camera = Camera("overhead", depth.shape[2], depth.shape[1],
                                    sample["focal_px"][0], sample["camera_center_m"][0],
                                    sample["camera_axes_in_plate"][0])
                    roof_center = (poses[0] @ [0, 0, HEIGHT, 1])[:3]
                    col, row = np.rint(camera.project(roof_center)).astype(int)
                    assert masks[0, row, col] == 1
                    expected_depth = (roof_center-camera.center) @ camera.axes[:, 2]
                    assert depth[0, row, col] == pytest.approx(expected_depth, abs=.0005)
                if path.stem.startswith("bridge"):
                    assert visible_ids == {1, 2, 3}
        assert len(targets) == (3 if split == "development" else 4)
        split_targets[split] = targets
    assert split_targets["development"].isdisjoint(split_targets["heldout"])
    with pytest.raises(FileExistsError):
        generate(output, seed=42, per_template=1)
