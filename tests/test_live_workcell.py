from copy import copy

import mujoco
import numpy as np

from planning.structure import Brick
from robotics.assembly import Assembly
from simulation.editor import Editor
from simulation.live_workcell import (ARM_BLUE, BRICK_TIME, SERVO_BLACK, WORKCELL_FLOOR_BRIGHTNESS,
                                      ZOOM_TIME, SupplyHandoff, workcell_display_model)
from simulation.vision_assembly import color_parts


def test_handoff_unstacks_top_first_and_finishes_at_live_supply_pose():
    trial = Assembly(((0, 0, 0, 0), (0, 0, 1, 90)))
    display = mujoco.MjData(copy(trial.sim.model))
    handoff = SupplyHandoff(trial, display)
    stock = trial.sim.data.qpos.copy()
    lower, upper = (trial.sim.model.joint(name).qposadr[0] for name in trial.names)

    handoff.apply(0.)
    expected = [Brick(*row).world_pose(handoff.origin)[:3, 3] for row in trial.instructions]
    np.testing.assert_allclose(display.qpos[lower:lower+3], expected[0])
    np.testing.assert_allclose(display.qpos[upper:upper+3], expected[1])

    handoff.apply(ZOOM_TIME+BRICK_TIME/2)
    np.testing.assert_allclose(display.qpos[lower:lower+3], expected[0])
    assert display.qpos[upper+2] > expected[1][2]

    handoff.apply(handoff.duration)
    np.testing.assert_array_equal(display.qpos, stock)
    np.testing.assert_array_equal(trial.sim.data.qpos, stock)
    assert trial.sim.data.time == 0.


def test_workcell_palette_matches_editor_without_recoloring_camera_model():
    editor = Editor()
    trial = Assembly()
    color_parts(trial)
    live = trial.sim.model
    original = live.geom_rgba.copy()
    table_material = live.geom("table").matid.copy()
    display = workcell_display_model(live, editor.model)
    floor = editor.model.geom("floor").rgba
    np.testing.assert_allclose(display.geom("table").rgba[:3], floor[:3]*WORKCELL_FLOOR_BRIGHTNESS)
    assert display.geom("table").rgba[3] == floor[3]
    assert display.geom("table").matid[0] == -1
    np.testing.assert_equal(live.geom("table").matid, table_material)
    plate = display.geom_bodyid == display.body("plate").id
    design_plate = editor.model.geom_bodyid == editor.model.body("plate").id
    np.testing.assert_array_equal(display.geom_rgba[plate], editor.model.geom_rgba[design_plate])
    for name, color in (("upper_arm_so101_v1", ARM_BLUE), ("sts3215_03a_v1", SERVO_BLACK),
                        ("sts3215_03a_no_horn_v1", SERVO_BLACK)):
        meshes = (display.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        visual = meshes & (display.geom_group == 2) & (display.geom_dataid == display.mesh(name).id)
        assert visual.any()
        np.testing.assert_allclose(display.geom_rgba[visual, :3],
                                   np.broadcast_to(color, (visual.sum(), 3)))
    np.testing.assert_array_equal(live.geom_rgba, original)
