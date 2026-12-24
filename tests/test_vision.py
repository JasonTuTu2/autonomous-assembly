from dataclasses import replace

import numpy as np
import pytest

from perception.layout import recover
from simulation.cameras import capture
from simulation.vision_demo import build_scene, pose_errors


@pytest.fixture(scope="module", params=["touching", "bridge"])
def scene(request):
    editor, target = build_scene(request.param)
    return editor, target, capture(editor)


def test_rgb_recovers_settled_layout(scene):
    editor, expected, frames = scene
    target, estimates = recover(frames)
    assert target == expected
    assert all(estimate.rms_pixels < 2 for estimate in estimates)
    for position_mm, angle_deg in pose_errors(editor, estimates):
        assert position_mm < 0.75
        assert angle_deg < 1.0


def test_rgb_rejects_missing_or_inconsistent_oblique_view(scene):
    _, _, (overhead, oblique) = scene
    with pytest.raises(ValueError, match="Both calibrated"):
        recover((overhead,))
    blank = replace(oblique, rgb=np.zeros_like(oblique.rgb))
    with pytest.raises(ValueError, match="same nonempty"):
        recover((overhead, blank))
    shifted = replace(oblique, rgb=np.roll(oblique.rgb, 70, axis=1))
    with pytest.raises(ValueError, match="no clear"):
        recover((overhead, shifted))
