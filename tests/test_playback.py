"""Exercise the build viewer loop without opening a desktop window."""
from contextlib import nullcontext
from types import SimpleNamespace
import sys

import numpy as np

import main


def test_build_speed_toggle(monkeypatch):
    keys = iter(["P", "9", "9", "9", "R"])
    frames = []

    def launch(model, data, key_callback, **kwargs):
        for name in ("gripper-face-side", "gripper-face-end"):
            assert model.camera(name).bodyid[0] == model.body("gripper").id

        def running():
            key = next(keys, None)
            if key is None:
                return False
            key_callback(ord(key))
            return True

        def record(texts):
            frames.append((texts[2], data.time / model.opt.timestep))

        return nullcontext(SimpleNamespace(
            cam=SimpleNamespace(lookat=np.zeros(3)),
            opt=SimpleNamespace(geomgroup=np.ones(6)),
            lock=nullcontext, is_running=running, set_texts=record, sync=lambda: None,
        ))

    monkeypatch.setattr(main.mujoco.viewer, "launch_passive", launch)
    monkeypatch.setattr(sys, "argv", ["main.py", "--assembly", "single"])
    main.main()
    np.testing.assert_allclose([n for _, n in frames], [16, 80, 96, 160, 0])
    for (label, _), speed in zip(frames, [1, 4, 1, 4, 1], strict=True):
        assert f"{speed}x" in label
    assert "PAUSED" in frames[-1][0]
