"""Check geometric layout recovery without per-brick mask proposals."""
import numpy as np
import pytest

from perception.silhouette import recover_silhouette
from simulation.cameras import capture_simulation, settled_scene


@pytest.mark.parametrize("background", [.24, [.12, .17, .35]])
@pytest.mark.parametrize("third", [False, True])
def test_recovers_a_same_color_stepped_stack(background, third):
    editor, expected = settled_scene(((-1, 0, 0), (0, 0, 0), (1, 0, 0), (0, 0, 0)), third=third)
    editor.model.geom_rgba[editor.model.geom_group == 0, :3] = background
    names = ("overhead", "oblique", "opposite") if third else ("overhead", "oblique")
    frames = capture_simulation(editor, names=names)
    cameras, images = [f.camera for f in frames], [f.rgb for f in frames]
    assert recover_silhouette(cameras, images) == expected
    with pytest.raises(ValueError, match="foreground"):
        recover_silhouette(cameras, [*images[:-1], np.zeros_like(images[-1])])
