from copy import copy

import mujoco
import numpy as np

from planning.structure import Brick
from robotics.assembly import Assembly
from simulation.cameras import WORKCELL_VIEWS, camera_mount_ids, camera_specs, draw_camera_mounts, sized_renderer
from simulation.editor import Editor
from simulation.gap_camera_concept import GAP_CAMERA, gap_camera_spec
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


def test_camera_mounts_follow_the_camera_poses_and_stay_out_of_feeds():
    trial = Assembly(cameras=[*camera_specs(shared_workcell=True), gap_camera_spec()])
    model, data = trial.sim.model, trial.sim.data
    mounts = camera_mount_ids(model)
    assert {model.camera(index).name for index in mounts} == {*WORKCELL_VIEWS, GAP_CAMERA}
    with sized_renderer(model, 320, 240) as renderer:
        renderer.update_scene(data, camera="overhead")
        original = renderer.render().copy()
        renderer.update_scene(data)
        count = renderer.scene.ngeom
        draw_camera_mounts(renderer.scene, model, data, mounts)
        assert renderer.scene.ngeom == count + 8
        for offset, index in enumerate(mounts):
            lens = renderer.scene.geoms[count+2*offset+1]
            np.testing.assert_allclose(lens.pos, data.cam_xpos[index], atol=1e-7)

        renderer.update_scene(data, camera="overhead")
        np.testing.assert_array_equal(renderer.render(), original)

        wrist = model.camera(GAP_CAMERA).id
        previous = data.cam_xpos[wrist].copy()
        data.qpos[trial.robot.qpos_indices[4]] += .2
        mujoco.mj_fwdPosition(model, data)
        assert np.linalg.norm(data.cam_xpos[wrist]-previous) > .001
        renderer.update_scene(data)
        first_marker = renderer.scene.ngeom
        draw_camera_mounts(renderer.scene, model, data, mounts)
        lens = renderer.scene.geoms[first_marker+2*mounts.index(wrist)+1]
        np.testing.assert_allclose(lens.pos, data.cam_xpos[wrist], atol=1e-7)
