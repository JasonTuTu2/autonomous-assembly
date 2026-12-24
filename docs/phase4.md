# Phase 4 · Calibrated RGB layout recovery

## Run the first milestone

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_demo --images builds/vision-touching
.\.venv\Scripts\python.exe -m simulation.vision_demo --scene bridge --images builds/vision-bridge
.\.venv\Scripts\python.exe -m pytest -q tests/test_vision.py
```

The demos settle bricks using the existing editor physics, then render overhead
and oblique RGB. The default scene has adjacent bricks at layer 0. The bridge
has two supports at layer 0 and one brick at layer 1, with the supports partly
occluded. Each demo prints an unordered Phase 3 target and the continuous
position and orientation errors before grid snapping. The optional image
output contains the two RGB views in PPM format.

## From metres to pixels

The fixed camera transforms are expressed relative to the plate's mating
surface. MuJoCo's camera looks along local −Z with +Y up. We flip those axes
for a camera frame with Z forward and Y down. Given a point `(X, Y, Z)` in
that frame, its image coordinates are `(fx X/Z + cx, fy Y/Z + cy)`.
We use square pixels, so `fx = fy`. A 75° diagonal field of view on a
640 × 480 image gives about 521 px focal length and 49.4° vertical FOV.
A point at 145 mm therefore moves about 3.6 px per millimetre of lateral
motion in the overhead image. The oblique view helps distinguish a
change in layer from a change in lateral position.

The camera model uses the nominal field of view of the Raspberry Pi Camera
Module 3 Standard as a reference. The demo uses exact simulated intrinsics
and extrinsics. Physical calibration, lens distortion, exposure, timestamps,
and calibration uncertainty are later work.

## From RGB to an unordered target

The demo assigns distinct colors to the bricks, using a neutral table and
plate. The estimator groups saturated pixels by color and matches the
same color across images. It projects the known 2×4 body and stud geometry
at each legal grid pose and compares the resulting bounding boxes with
the image measurements. A partly hidden brick can have a smaller visible
box. The score allows a single inward-clipped edge per image. An edge
outside the projected box still counts against the fit.

The best grid hypothesis must fit both views and beat the next candidate
by a fixed pixel margin. The continuous least-squares fit starts from
that hypothesis and is reported separately. It estimates XYZ and yaw
while assuming upright bricks. The resulting grid target must pass
Phase 3 overlap and support checks. Missing views, inconsistent color
sets, and ambiguous fits raise errors. The estimator receives RGB and
calibration only. The demo reads simulator poses to evaluate its output.

The first bridge run failed because the upper brick hid part of the
supports in both images. Scoring all four box edges as equally visible
penalized the correct hypotheses. The one-edge rule recovered that case.
It can still fail with heavier occlusion or if a brick shares a color.
A brick fully hidden from both views can go undetected.

## Simulation measurements

| Scene | Correct grid layout | Worst raw position error | Worst raw orientation error |
| --- | --- | ---: | ---: |
| Touching | 2 of 2 bricks | 0.183 mm | 0.237° |
| Bridge | 3 of 3 bricks | 0.384 mm | 0.017° |

These are controlled demo scenes using five available palette colors and
synthetic calibration. They establish a runnable camera-to-target path.

## Synthetic instance dataset

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_dataset builds/vision-dataset --seed 42
```

The default run writes 14 paired scenes. Each scene settles using editor
physics before the renderer captures RGB, depth, and geometry IDs from
both cameras. The geometry IDs identify the frontmost rendered surface,
so a brick hidden behind another contributes only its visible pixels.
The generator varies in-plane rotations and translations, brick colors,
table and plate appearance, and light position and intensity. Half of
each template's default samples use a common color for all bricks.

Development contains a single, an adjacent pair and a five-brick tower.
Held-out contains a side-by-side pair, a bridge, a cross and a stepped stack. Transformed
copies of each template and both views of each scene stay in their
assigned split. This is a small pipeline-validation corpus.

Each compressed NumPy file opens with `np.load(path, allow_pickle=False)`.

| Field | Convention |
| --- | --- |
| `rgb` | uint8, view × height × width × RGB channel |
| `depth_m` | Optical-axis depth in metres, view × height × width |
| `instance_ids` | Visible ID per pixel, 0 for background |
| `boxes_xyxy` | Visible boxes, inclusive minima and exclusive maxima, all −1 when invisible |
| `plate_from_brick` | 4×4 transforms from brick coordinates to the plate frame, metres |
| Camera fields | View names, focal lengths, camera centers and camera axes in plate coordinates. Principal point is the image center in pixel-center coordinates. |
| `target_json` | Canonically sorted Phase 3 grid layout for scene-level scoring |

Pose and box rows use instance ID minus one. The target JSON has its own
sort order. The RGB layout demo still receives only camera calibration
and RGB. At an off-center overhead location, perspective exposes a side
wall, whose depth differs from the roof. The depth test therefore
projects a known roof point and compares depth at that pixel.

## 4.3 · Brick instance segmentation

Mask R-CNN proposes object regions and predicts a binary mask per retained
region. YOLO11n-seg predicts boxes and mask coefficients in one forward
pass. A separate mask per brick allows both approaches to represent
two touching bricks with the same color.
[TorchVision Mask R-CNN](https://docs.pytorch.org/vision/main/models/mask_rcnn.html) ·
[Ultralytics segmentation format](https://docs.ultralytics.com/datasets/segment)

Generate the comparison dataset from PowerShell:

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_dataset builds/vision-seg-data --seed 42 --per-template 10
```

In Ubuntu WSL, use the ROCm Python environment established for this project:

```bash
source ~/venvs/autonomous-assembly-ml/bin/activate
pip install numpy==1.26.4 opencv-python==4.11.0.86 ultralytics==8.3.228
cd /mnt/c/Documents/Projects/automonous-assembly/builds
PYTHONPATH=.. python -u -m perception.train_segmentation vision-seg-data vision-seg-run
```

The benchmark reserves two full development scenes per template for
validation, keeping both views together. Both models use the remaining
48 training images. The 80 held-out images are used for the final
comparison. Mask R-CNN trains its proposal, box and mask heads with a
frozen COCO backbone for six epochs, using exact masks and a 256-pixel
short image side. YOLO trains for 25 epochs at 480 pixels and
fine-tunes its nano segmentation checkpoint with the largest exterior
polygon per instance. That conversion can omit holes and disconnected
visible fragments. Both models are scored against the original pixel
masks and receive only RGB at inference.

Mask IoU is the intersection area divided by the union area. Predictions
are sorted by confidence and matched to at most one reference instance
per view. A merged mask can receive credit for one brick at most.
`metrics.json` reports AP at IoU 0.50, mean AP over 0.50 to 0.95, and
missed and extra instances at a 0.25 confidence cutoff and IoU 0.50.
The output includes checkpoints and overlays for a same-color touching
pair and bridge.

Run a checkpoint on an RGB image from the same WSL directory:

```bash
PYTHONPATH=.. python -m perception.detect_bricks image.png \
  vision-seg-run/yolo/weights/last.pt detected.png
```

For Mask R-CNN, use `vision-seg-run/mask-rcnn.pt` and add
`--model mask-rcnn`. The command prints retained instance confidences
and saves a mask overlay at the input resolution.

### Held-out results

Seed 42, 80 held-out RGB views containing 217 visible bricks. Both models
trained on the RX 7700 XT. The counts use a score cutoff of 0.25 and
one-to-one matching at mask IoU 0.50.

| Model | Mask AP50 | Mask AP50–95 | Matched | Missed | Extra |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mask R-CNN | 0.557 | 0.241 | 141 | 76 | 175 |
| YOLO11n-seg | 0.659 | 0.402 | 147 | 70 | 70 |

| Same-color subset | Visible bricks | Mask R-CNN matched | YOLO11n-seg matched |
| --- | ---: | ---: | ---: |
| Side-by-side touching pair | 20 | 9 | 11 |
| Bridge with partly occluded supports | 30 | 17 | 21 |
| All same-color views | 109 | 60 | 67 |

YOLO had higher mask AP and fewer extra instances in this run. Neither
checkpoint recovered every visible brick consistently. For example,
both reported two instances on the three-brick same-color overhead
bridge used in the preview. The bridge scores combine both cameras
and include the upper brick. These measurements cover synthetic scenes
and two specific training configurations with different resolutions
and epoch counts. Keep the pose-recovery gate independent of detector
confidence while collecting more touching and occluded examples.

## 4.4 · Two-view association and pose recovery

The detector returns an unordered set of masks in each camera. For each
possible cross-view pair, project the same legal brick poses into both
images and score their visible bounding-box edges. Search the at most
120 one-to-one assignments, then check the winning assignment and pose
margins. Accepted targets must have legal, non-overlapping footprints
and support. Continuous XYZ and yaw refinement uses both calibrated views.
This first implementation uses the mask bounds and an upright grid prior.
It assumes all bricks are represented in both views. Equal counts alone
cannot reveal a brick missed by both cameras.

Run the known successful learned-mask case from the project root in WSL:

```bash
python -m perception.evaluate_layout builds/vision-seg-data/heldout/cross-009.npz \
  --weights builds/vision-seg-benchmark/yolo/weights/last.pt
```

Pass the whole `heldout` directory to evaluate all 40 scenes. With exact
visible masks, 37 recovered the exact layout and 3 stepped layouts were
rejected. With the frozen YOLO checkpoint at confidence 0.25, 1 scene
recovered the exact layout and 39 were rejected. There were zero incorrect
accepted layouts in either run. YOLO rejections were 29 count mismatches,
9 weak two-view grid fits and 1 ambiguous association. These results
do not establish sufficient coverage for autonomous planning.

### Expanded development run

Four additional development-only families add touching and stacked
examples. With `--expanded` and ten samples per family, YOLO trained
on 112 images and validated on 28 images for 35 epochs. The original
40 held-out scenes were replayed for comparison. Mask AP50 increased
from 0.659 to 0.797 and AP50–95 from 0.402 to 0.546. Exact layouts
increased from 1/40 to 6/40, with the remaining 34 rejected and no
incorrect layouts accepted. The optional `--corroborate` detector mode
deduplicates masks and allows weak detections when the two cameras
agree on a single target. It also passed 6/40 in this replay.
On this WSL run, the median YOLO time for a pair of saved views was
28.91 ms including preprocessing and mask transfer. The median geometry
time among the six accepted pairs was about 26 ms. These timings omit
camera capture, network transport, and motion.

At 640-pixel YOLO input, the same development set produced 0.787 mask
AP50 and 0.559 AP50–95. Exact layouts increased to 7/40 with zero
incorrect acceptances. The additional success was `side-by-side-004`,
a same-color touching pair. Choosing a confidence cutoff on development
validation did not improve the 480-pixel frozen replay. Neither
detector configuration made camera-driven motion generally reliable.

To reproduce the expanded comparison, generate the development data in
PowerShell and run training from the project's `builds` directory in WSL:

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_dataset builds/vision-expanded --seed 42 --per-template 10 --expanded
```

```bash
PYTHONPATH=.. python -m perception.train_segmentation vision-expanded vision-yolo-expanded \
  --yolo-only --yolo-epochs 35 --heldout vision-seg-data/heldout
```

The native Windows replay takes the JSON emitted by the WSL layout
evaluator. Run with `--visual-pickup --visual-align` for the full RGB
feedback experiment:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.vision_run builds/vision-yolo-expanded/layout-final.json builds/vision-assembly-replay.json --visual-pickup --visual-align
```

The JSON report includes local position and yaw uncertainty from the
pose-fit Jacobian, with a 0.5 px minimum edge-noise assumption. A
rank-deficient fit reports missing uncertainties. These estimates hold
calibration fixed and exclude occlusion bias. The calibration-stress
demo separately tests sensitivity to focal drift and lens warp.

### Calibration and camera stress

Run `python -m perception.calibration` in the OpenCV environment on WSL.
OpenCV detected all 16 synthetic checkerboards and fitted focal length
to 517.43 px against the nominal 521.29 px at 0.115 px RMS reprojection
error. Separate exact-correspondence checks exercise PnP, nonlinear
refinement, and triangulation. They verify the coordinate transforms.
The running brick estimator uses projected bounds and an upright prior.
It does not yet derive stud correspondences for general 6D PnP.

Run the RGB bridge demo with `--stress noise`, `--stress calibration`,
`--stress dropout`, or `--stress latency`. It recovered the layout at
80% exposure with 3 grey levels of Gaussian noise, and with simulated
radial warp plus a 1% focal calibration error. Missing oblique RGB and
200 ms stale frames both withheld the layout. These are controlled
simulation perturbations. Real camera error and timing still need
measurements on the actual mounts.

## 4.5 · Camera-driven assembly

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_assembly --visual-pickup --visual-align --images builds/vision-replica-rgb
```

The source and replica are separate MuJoCo scenes. The source RGB target
goes to Phase 3 structural search and robot reachability checks. The
replica uses color-separated supply bricks for the live pose experiment.
Calibrated supply cameras fit the pickup pose and use ray intersection
to check lift height. The lift check uses the center of the visible
color region and needs two agreeing views. It does not try to recover
a precise pose while the jaws hide edges. The fixture position is
used within a 0.2 mm uncertainty band. A second rig estimates the held
brick before and after alignment. Accepted support observations provide
translational drift estimates for upper layers. A 0.3 mm depth clearance
accounts for uncertainty in the guided descent. Contact, load, stud
engagement, collision checks, and the independent simulator verifier
remain active. Some safety, fallback recovery, and support-tilt
calculations still use simulator state.

After retraction the camera guard checks the observed occupied studs,
layer, continuous position and yaw, and freshness. A tracker assigns
IDs by gated 3D proximity and estimates speed from consecutive camera
timestamps. Unseen tracks expire and are never returned as current
observations. The guard recaptures twice on camera errors. When an
empty gripper obscures the plate, it can try a collision-screened park
move before recapture. An alternate oblique camera can supply another
calibrated pair when the main pair cannot recover a layout. Competing
successful pairs must agree. Persistent problems halt with a typed
visual fault.

To hand off a learned target, pass `--target-out builds/target-from-rgb.json`
to the single-scene WSL evaluation, then pass `--target builds/target-from-rgb.json`
to the Windows assembly command. The learned single-brick engineering
demo verified at 0.179 mm and 0.573°. An offset development placement
verified at 0.139 mm and 0.583° after one slower visual correction.

The held-out end-to-end RGB feedback replay verified **1/40**. The
verified scene was a differently colored side-by-side pair at 0.154 mm
and 0.586° final simulator error. Thirty-four scenes
were withheld at target recovery. Of six layouts that reached motion,
three exceeded the 2 mm visual correction envelope and two hit the 4 N
insertion abort. Using simulator-based alignment with the same camera
pickup and placement checks verified 4/40. This isolates part of the
gap between seeing the target and guiding a loaded gripper.
The 640-pixel checkpoint retained the same 1/40 full-feedback success.
Its additional same-color layout exceeded the visual alignment envelope,
then verified at 0.218 mm and 0.617° in a diagnostic run with simulator
alignment and visual pickup and placement checks.
The checked park move recovered a blocked first-placement
view on an earlier cross experiment, which subsequently stopped on a
release contact. An experimental extra low-angle view and an incremental
press both regressed the successful single-brick demo and were removed.

The Phase 4 research prototype demonstrates the pipeline. Multi-brick
autonomy remains open. The main open work is occlusion-aware held-brick
pose estimation, pose uncertainty propagated into seating, and motion
recovery using observations for fallen or heavily occluded bricks.
Hardware synchronization, transport latency, measured lens calibration,
and physical force/placement validation remain future experiments.

### Held-brick occlusion replay

On `side-by-side-004`, the overhead camera lost the held brick entirely.
The oblique bounds agreed with simulator truth to within 0.5 px. In the
alignment camera, the gripper hid the top edge by 12.53 px. The original
fit chose which edge to discard from the commanded seed and could fit
the wrong visibility hypothesis with a low pixel residual.

The fallback now checks the fitted direction of each clipped edge and
rejects nearly tied but spatially different solutions. Simulator truth
was logged for this comparison and was not passed to the fit.

| Measurement | Camera XYZ (mm) | Simulator XYZ (mm) | 3D error |
| --- | --- | --- | ---: |
| Original first alignment | 220.34, −46.18, 14.97 | 217.96, −42.54, 12.63 | 4.94 mm |
| Fixed first alignment | 217.72, −42.19, 12.35 | 217.96, −42.54, 12.63 | 0.51 mm |
| Fixed after correction, before seating | 217.99, −43.94, 12.19 | 218.23, −44.31, 12.54 | 0.56 mm |

On the same frozen 640-pixel replay, all six prior motion failures
reached seating. Each stopped on the existing 4 N overload check,
including `side-by-side-004` at 4.01 N. The end-to-end total remained
1/40. The regression uses the recorded pixel bounds and checks the
occluded fit independently of the insertion controller.

### Contact-guided seating replay

The first loaded samples for `side-by-side-004` showed the camera-aligned
brick contacting at a bottom height of 11.38 mm. The passing
simulator-aligned run first showed load at 9.82 mm, then connected near
9.68 mm. The camera-aligned attempt stayed near 11.05 mm while the
normal load climbed to the 4 N abort.

A visual correction above 1.5 mm now selects guarded seating for the
rest of that trial. The guard stops the press at engagement or at 3.2 N,
while the 4 N abort remains active through pressing, unloading, and
release. If the studs have not engaged, the arm unloads vertically
before moving 0.4 mm in the lateral direction of the measured contact
normals. If that direction is too weak, it uses the initial visual
correction as a fallback search axis. Retries share the existing
two-per-placement and four-per-build budgets. An end grip in guarded
mode uses 6 mm of extra hover clearance before correcting over a neighbor.

The simulator-aligned reference peaked at 3.86 N and verified at
0.218 mm and 0.617°. The contact-guided RGB replay verified at 0.219 mm
and 0.480° and peaked at 3.30 N. The frozen benchmark improved from
1/40 to 2/40, retaining `side-by-side-009` and adding
`side-by-side-004`. Thirty-three layouts were still withheld by
perception. Of the five motion failures, four exhausted their bounded
seating retries and one still reached the 4 N abort.

### Two-view target recovery follow-up

The baseline rejected 33 of 40 frozen layouts. Of those, 28 had unequal
detection counts, three had ambiguous assignments, and two lacked a
clear grid fit. At mask IoU 0.50, 25 rejected scenes contained a missed
instance and 21 contained an unmatched detection. Only three scenes
truly had unequal visible instance counts. These categories can overlap.

The proposal fallback combines original and horizontally flipped YOLO
predictions, merging repeats in the original camera coordinates. When
the baseline rejects, it searches for a supported grid layout using
one-to-one pairs of mask proposals. Proposals can differ in number and
confidence rank across views. Every accepted brick still needs a mask
proposal from each view. The layout must explain the strong detections
and beat the next distinct layout by the geometry score margin.

On 14 reserved development scenes, correct recovery improved from 8
to 9 with zero wrong acceptances. On the frozen 40, the baseline was
7 correct, 33 rejected, and 0 wrong. The fallback recovered 19 correct
layouts, rejected 21, and wrongly accepted 0. The gains were four
bridges, four crosses, and four touching pairs. Same-color recovery
rose from 1/20 to 11/20. All ten stepped stacks still rejected.

```bash
python -m perception.evaluate_layout builds/vision-seg-data/heldout \
  --weights builds/vision-yolo-640/yolo/weights/last.pt --yolo-size 640 --proposals \
  --output builds/vision-yolo-640/layout-proposals.json
```

### Opposite-camera and controller replay

The original 19 accepted two-view layouts were replayed with the same
YOLO targets and visual pickup and replica checks. Simulator-assisted
alignment verified 13/19. The RGB alignment path verified 3/19.
The remaining simulator-assisted runs stopped at visual verification.
The RGB runs had 10 failed connections, five insertion overloads, and
one alignment retry limit. Twenty-one targets were rejected before
motion in both comparisons.

For the camera experiment, the original two RGB captures and labels
were retained byte for byte. A third capture was rendered from the
opposite side using the same settled brick transforms and appearance
settings. The detector weights stayed fixed. Accepting a sole candidate
from any pair yielded 22 correct, 14 rejected, and 4 incorrect layouts.
The stricter experimental option requires both alternate pairs to
agree on a new layout and rejects conflicting pair results. It yielded
18 correct, 22 rejected, and 0 incorrect layouts. The default remains
the two-view pipeline at 19 correct, 21 rejected, and 0 incorrect.

The held-brick estimator can use a robot-only silhouette derived from
the model's link geometry and simulated encoder state to score clipped
edge hypotheses. If the first pose is unavailable or outside the
correction envelope, the controller can take a second observation
4 mm higher within the existing retry budget. The guarded seating
path records remaining depth and recent force rise. It unloads before
a lateral adjustment when contact provides a direction. When it does
not, it unloads, reobserves, and requires a bounded correction justified
by the new measurement. The 4 N abort is unchanged.

The revised controller verified the same three of 19 RGB layouts and
kept the same failure counts. These changes add recovery options and
diagnostics. The replay did not demonstrate better overall seating
or held-brick pose accuracy.

### Rehearsed automatic builds and close-view evaluation

A successful live scan now runs a bounded rehearsal in a separate
MuJoCo workcell before starting the viewer. The first attempt uses the
planner's selected order and grips. If it fails, up to eight total
attempts can screen and test alternate width/length grips for the same
target. A sequence must complete the ordinary physical collision, force,
connection, and final-pose checks before the viewer replays it. RGB
still supplies the target, and simulator feedback supplies motion
alignment. No poses from the rehearsal are copied into the viewer.

The complementary 480 px detector supplies proposals only when the
640 px path withholds a layout. On the frozen 40 this recovered
`bridge-009`, for 20 correct, 20 withheld, and zero wrong layouts.
All 20 accepted layouts verified in the simulator-assisted rehearsal
benchmark. The saved three-brick scan `scan-1ltrzz_y` automatically
selected width, length, length, with final errors of 0.365 mm and
0.565° and a 3.43 N peak. Camera-guided alignment on this stack still
stopped at seating despite an orthogonal-retry experiment.

The experimental `--close-align` camera adds a lower, closer oblique
view while the arm carries the brick. It rejects disagreement with the
wide fit. On the original 19 accepted targets it verified 2/19,
compared with 3/19 for the standard RGB alignment rig. It stays off by
default. The improvement in the automatic demo comes from verified
simulator-assisted grip selection. It does not establish reliable
camera-only manipulation or physical deployment readiness.

A subsequent checkpoint trained on 20 additional, physically settled
development-only offset stacks recovered 18/40 on its own. None of
the ten stepped stacks passed. Used only after the original and
complementary 480 px proposals fail, it adds `bridge-000`. The final
editor detector order recovered **21 correct / 19 withheld / 0 wrong**
on the frozen set. The 20 previously accepted layouts were identical,
and the newly accepted bridge also passed rehearsal at 0.123 mm,
0.325°, and 3.05 N. The simulator-assisted workflow therefore verified
all 21 accepted layouts. Inference uses only RGB and camera calibration.
