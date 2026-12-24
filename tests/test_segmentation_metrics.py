import numpy as np
import pytest

from perception.segmentation_metrics import Prediction, instance_masks, summarize


def test_masks_are_scored_one_to_one():
    truth = instance_masks(np.array([[1, 1, 2, 2], [1, 1, 2, 2]]))
    union = np.any(truth, axis=0)
    merged = summarize([(Prediction(union[None], np.array([.9])), truth)])
    assert (merged["matched"], merged["false_positive"], merged["missed"]) == (1, 0, 1)
    assert merged["mask_ap50"] == pytest.approx(51/101)
    assert merged["mask_ap"] == pytest.approx(51/1010)

    duplicated = np.stack([truth[0], truth[0], truth[1]])
    result = summarize([(Prediction(duplicated, np.array([.9, .8, .2])), truth)])
    assert (result["matched"], result["false_positive"], result["missed"]) == (1, 1, 1)
    assert .5 < result["mask_ap50"] < 1


def test_no_predictions_counts_visible_bricks_as_missed():
    truth = instance_masks(np.array([[0, 1, 2]]))
    prediction = Prediction(np.empty((0, 1, 3), dtype=bool), np.empty(0))
    assert summarize([(prediction, truth)]) == dict(
        images=1, instances=2, mask_ap50=0, mask_ap=0, matched=0, false_positive=0, missed=2)
