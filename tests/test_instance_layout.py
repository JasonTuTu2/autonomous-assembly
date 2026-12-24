import numpy as np
import pytest

from perception.camera import Camera
from perception.instance_layout import (ViewProposals, merge_detections, recover_instances,
                                        recover_scored, recover_three_views, recover_with_proposals)
from perception.segmentation_metrics import Prediction, instance_masks
from simulation.cameras import settled_scene
from simulation.vision_dataset import TEMPLATES, annotations, appearance


def test_association_uses_geometry_instead_of_instance_order():
    editor, reference = settled_scene(TEMPLATES["heldout"]["bridge"])
    appearance(editor, np.random.default_rng(42), same_color=True)
    data = annotations(editor)
    masks = [instance_masks(ids) for ids in data["instance_ids"]]
    height, width = data["instance_ids"].shape[1:]
    cameras = [Camera(str(name), width, height, focal, center, axes)
               for name, focal, center, axes in zip(
                   data["camera_names"], data["focal_px"], data["camera_center_m"],
                   data["camera_axes_in_plate"], strict=True)]
    target, estimates = recover_instances(cameras, (masks[0], masks[1][[2, 0, 1]]))
    assert target == reference
    assert all(e.rms_pixels < 2 for e in estimates)
    strong = Prediction(masks[0], np.array([.9, .9, .9]))
    weak = Prediction(masks[1][[2, 0, 1, 1]], np.array([.9, .9, .18, .17]))
    assert recover_scored(cameras, (strong, weak))[0] == reference
    # One camera ranks a visible support below the normal cutoff. Its
    # flipped pass recovers it and duplicates an already strong detection.
    raw = Prediction(masks[1][[2, 0, 1]], np.array([.9, .9, .08]))
    flipped = Prediction(masks[1][[0, 1]], np.array([.85, .18]))
    fused = merge_detections(raw, flipped)
    assert len(fused.masks) == 3
    assert recover_with_proposals(cameras, (ViewProposals(strong, strong),
                                            ViewProposals(raw, fused)))[0] == reference

    with pytest.raises(ValueError, match="agree on a count"):
        recover_instances(cameras, (masks[0], masks[1][:-1]))
    with pytest.raises(ValueError, match="Ambiguous"):
        recover_instances(cameras, (masks[0], masks[1][[0, 0, 2]]))


def test_opposite_view_cannot_rescue_a_layout_from_only_one_pair(monkeypatch):
    from types import SimpleNamespace
    import perception.instance_layout as layout

    cameras = tuple(SimpleNamespace(name=name) for name in ("overhead", "oblique", "opposite"))
    views = (None, None, None)

    def pair(cameras, _):
        if {camera.name for camera in cameras} == {"overhead", "opposite"}:
            return "candidate", ()
        raise ValueError("Pair rejected")

    monkeypatch.setattr(layout, "recover_with_proposals", pair)
    with pytest.raises(ValueError, match="did not corroborate"):
        recover_three_views(cameras, views)
