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

### Always-on simulation and silhouette recovery

The live editor samples both simulated cameras every 100 ms while the
viewer runs. **V** submits the current observations for inference. The
experimental replica runner samples throughout motion, with additional
captures at control checkpoints. A shared camera buffer checks capture
age, camera identity, and timestamp skew before handing frames to
perception. Its packet interface also accepts independently timed camera
producers. The replica can verify a placement with an alternate camera
pair when a primary view is unavailable.

The additional development curriculum uses 120 scenes from 12 template
families, including three new offset-stack families. The 30-epoch Radeon
training run reached 0.827 mask AP50 and 0.685 mask AP50–95 on the original
held-out set. Using it as the fourth checkpoint recovered one additional
bridge with the earlier routes preserved.

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_dataset builds/vision-occlusion-curriculum-v2 --seed 127 --per-template 10 --expanded --stack-curriculum --occlusion-curriculum
```

Run training from `builds` in the existing WSL ROCm environment.

```bash
PYTHONPATH=.. python -m perception.train_segmentation vision-occlusion-curriculum-v2 vision-yolo-occlusion-v2 --heldout vision-seg-data/heldout --yolo-only --yolo-size 640 --yolo-epochs 30
```

The final four-checkpoint and silhouette replay used a median 269 ms for
detector inference and mask transfer, and 285 ms for geometry, per pair of
saved frames on the benchmark run. These timings exclude live camera
transport and arm motion.

The geometric check compares the union of
projected brick silhouettes with colored foreground from both cameras.
The search uses legal grid poses and stud support, and rejects layouts
when different arrangements explain the pixels nearly equally well.
The background model estimates chromaticity outside possible brick
projections when a fixed saturation cutoff cannot separate the scene.
Consistent silhouettes can recover withheld layouts. A disagreement with
a confident detector layout halts the scan.
Silhouette recovery produces a discrete target and does not measure
individual continuous poses. The updated frozen regression result is
**40 correct, 0 withheld, 0 wrong**, including **10 of 10 stepped stacks**.
A second set with different layouts returned **35 correct, 5 withheld,
0 wrong**. The frozen set is `builds/vision-seg-data/heldout`. It informed
debugging and is a regression measure.
The 19 newly recovered layouts all verified in simulator-assisted
rehearsal. Earlier rehearsals verified the original 21 accepted layouts.

The camera-guided experiment keeps a coarse RGB held-brick track through
approach and seating. The fitter can use a fresh, nearby track as a seed
when the original fit fails. It still requires a new camera pose for the
correction. Upper-layer support poses use observed position and yaw.
On a recovery attempt, a loose brick needs agreeing views and a fresh
pose before the controller attempts a re-pick. The independent MuJoCo
contact, connection, and final-pose checks remain active.
A controlled two-brick collapse replay re-located both displaced bricks,
rebuilt the stack, and verified at 0.262 mm and 3.34 N peak. A second
checkpoint with a substantially rotated brick reached both pickups and
halted at final camera verification.

Experimental contour fitting uses image extrema in twelve directions
to refine held-brick translation, yaw, roll, and pitch. The controller
uses the refined translation. The bounds fit and the contour fit succeed
on different layouts. `--pose-fit auto` starts with bounds and can try
contours in a fresh simulated workcell after a failure.

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_assembly --visual-pickup --visual-align --pose-fit auto
```

Camera-guided motion still fails on many inputs. That command exercises
the experimental control path. The main editor workflow continues to
use simulator-assisted placement.
The frozen bounds-then-contour motion replay verified **9 of 40**
layouts. Its remaining failures included the 4 N insertion abort,
unexpected contact, and placement observations outside tolerance.

### Low third camera for insertion

The replay used 23 frozen targets that previously stopped during alignment,
correction, or seating. Both camera configurations used contour fitting,
the same pickup and placement checks, and the 4 N abort threshold.
`--held-camera-rig two` uses overhead and oblique RGB for the held brick.
`--held-camera-rig low-third` adds a view from the opposite side, about
15° above the plate plane and aimed 18 mm above the plate.

The two-view fit stopped on insufficient visibility in all 23 trials.
The low view produced a held-brick pose in all 23, and the arm verified
`bridge-000` and `bridge-003` at 2.62 N and 2.57 N peak. Ten trials
tripped the 4 N abort, and six halted without stud engagement. The
largest load measured on an aborting physics step was 4.26 N. This
comparison covers selected prior failures and leaves the default rig
unchanged.

### Wrist camera follow-up

`--held-camera-rig wrist` adds a camera on the gripper body to the
low-third rig. It looks diagonally across the jaws. The four matched
first-alignment snapshots had a median position error of 0.094 mm with
the wrist view and 0.119 mm with the fixed views. This compares the
held-brick pose to simulator truth and does not measure stud alignment.

On the same 23 layouts, the wrist rig verified one build and tripped
the unchanged 4 N abort 12 times. The low-third rig verified two and
tripped that abort ten times. The wrist rig stays opt-in.

### Final-descent alignment

The default held-brick pose rig now uses the overhead, oblique and low
fixed views. With this rig, the controller uses the contour fit and
rechecks the held brick near the studs when the preceding observation
was taken higher up. It compares the new observation with the expected
pose after the downward move, applies a bounded lateral correction if
needed, and recomputes the press depth. The target comes from the
calibrated grid and observed supports.

The 23-layout replay still verified two builds. The final check reduced
force aborts from ten to nine. One former force abort instead stopped at
final orientation verification, at 1.060° against a 1° limit. A closer
checkpoint on the multi-brick cases caused additional contact or
visibility failures and was dropped. The insertion abort remains 4 N.

### Single-brick AprilTag comparison

`python -m simulation.apriltag_demo --yaw 90 --high-resolution --output builds/apriltag-hi-yaw90.json`
runs a marked brick and an unmarked control through the same fixed-camera
controller with the same 4 N abort threshold. The demo requires OpenCV
with the ArUco module. The tag is a 6.8 mm AprilTag 16h5 square plus its
white border. It is rendered on a long face without changing collision
geometry or mass. Use `--opposite-end` to move the tag along that face.

At 1280×960, the 90° trial had 0.040 mm median position error from contours
and 1.247 mm from the tag. The unmarked brick seated at 3.29 N and the
marked brick stopped at final alignment. At 0°, moving the tag toward the
opposite end of the face made it readable, but the press still tripped
the force abort. The unmarked 0° control seated at 2.57 N. These are
single-brick simulation trials using the existing camera positions.

### Single-brick four-dot comparison

Four 2.4 mm white dots sit on a long face and an end face of the brick.
The controller matches dot centroids near their predicted locations and
fits the brick pose using calibrated views. Simulator truth scores the fit
and supplies the existing force checks. The dots add no mass or contacts.

At 1280×960, both marked trials seated under the same 4 N limit. At 90°,
median position error was 0.031 mm with dots and 0.040 mm with contours.
At 0°, after moving the end-face dots to the opposite end, the errors
were 0.035 mm and 0.065 mm respectively. That 0° marked placement
tripped the force stop at 640×480. Before moving the end-face dots,
neither resolution gave enough visible dots for a 0° pose.

```powershell
.\.venv\Scripts\python.exe -m simulation.dot_marker_demo --yaw 90 --high-resolution --output builds/dots-90-hi.json
.\.venv\Scripts\python.exe -m simulation.dot_marker_demo --yaw 0 --opposite-end --high-resolution --output builds/dots-0-opposite-hi.json
```

Those marked runs used different dot placements for the two orientations.
They did not measure accuracy on physical bricks.

### One marker layout for both orientations

The follow-up used simulated visibility to choose four dots on the
two short end faces. Each face has two 2.4 mm dots arranged diagonally.
In a shared brick coordinate frame, the centers are 5 mm to either side
of the transverse centerline. On one end, the −5 mm side is 8 mm up
from the bottom and the +5 mm side is 2 mm up. On the other end, reverse
those heights. The dot estimator weights detected pixels by brightness
to estimate their centers.

The same pattern seated one brick at both 0° and 90° at 640×480. Peak
forces were 2.47 N and 3.20 N under the 4 N threshold. This is a centered
single-brick trial with the width grip and the existing camera mounts.

```powershell
.\.venv\Scripts\python.exe -m simulation.dot_marker_demo --end-face-layout --yaw 0 --output builds/dots-shared-0.json
.\.venv\Scripts\python.exe -m simulation.dot_marker_demo --end-face-layout --yaw 90 --output builds/dots-shared-90.json
```

### Four dots on every brick

The paired replay used the same 23 previously difficult layouts at
640×480 with the 4 N abort threshold. The unmarked control verified
2 of 23 with nine force aborts. Marking every brick and using the dots
for held-brick alignment verified 4 of 23 with three force aborts.
There was no overlap between the passing layouts. Median position
error at the first alignment checkpoint across the paired trials
fell from 0.158 mm to 0.098 mm. Some marked trials still halted because
the held-brick pose or the placed layout could not be verified.

### Tracking fallback and compliant seating

The hybrid replay lets the contour estimator take over when the dot
fit fails or suggests an excessive correction. It switched to contours
13 times and verified 4 of 23 layouts, the same count as dots alone.

Contact traces record the simulated depth, tilt and projected stud
distances at initial contact, during the load rise and at the abort.
In two traced jams, studs contacted socket tubes about 1.6 mm above
the seated height while the held brick was tilted by 1.6–2.0°. A passing
bridge contacted the baseplate about 0.3 mm above seated height.

The experimental wrist uses two lateral spring slides with ±0.35 mm
nominal travel per axis. The force-guided press unloads at 3.2 N when
engagement has not occurred and can retry with a bounded correction.
Together these changes verified 2 of 23 with zero 4 N aborts. Eleven
layouts stopped because the studs did not engage. Separate four-layout
pilots verified one with the spring alone and zero with force-guided
seating alone. These settings are available through the benchmark
options `--mode hybrid`, `--mode compliant`, `--mode spring-only`
and `--mode force-only`.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.dot_markers builds/vision-yolo-occlusion-v2/layout-frozen-background.json builds/vision-yolo-occlusion-v2/replay-low-third-vs-two.json builds/vision-yolo-occlusion-v2/replay-four-dot-pairs.json
```

OpenCV can also fit intrinsics and distortion from checkerboard images.
The adapter rectifies RGB into the same pinhole model as the simulator.
The general six-axis fitter supports indexed features across different
view subsets. Its tilted-pose test uses known correspondences. Automatic
feature identification for arbitrary brick tilt remains open.

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_demo --scene bridge --stress mount
.\.venv\Scripts\python.exe -m simulation.vision_demo --scene bridge --stress skew
```

The second command intentionally withholds the layout when camera timestamps
differ by 40 ms. Physical capture and timing measurements remain outside
the current simulation scope.

### Verify a support hidden from overhead

In the saved five-brick replay, the center base brick and its two side
neighbors seated before the first upper layer connected. The RGB check
then stopped at four connected bricks and three visually verified bricks.
The peak simulated load was 2.24 N. The upper layer hid the center support
from overhead, and the side neighbors clipped its projected bounds in the
oblique views. Parking the empty arm cleared the robot from the view but
left the brick-to-brick occlusion.

When too few camera pairs can fit a brick's full outline, the verifier
checks visible straight body edges against the calibrated projection.
It fits position and yaw from at least two fresh views and rejects weakly
constrained fits or excessive residuals. The existing pose tolerances
still apply. The fit uses the target and RGB images. MuJoCo supplies the
separate contact, connection and stability checks, including the 4 N
seating stop.

The first replay with this change visually verified the four-brick
prefix and reached the fifth pickup. At its lift checkpoint the gripper
hid most of the brick from the supply-top camera. The box midpoint in
that view biased the triangulated center. The supply-front and
supply-side views could still fit the known brick outline near the
commanded lift pose. That two-view shape fit is now a fallback when both
center estimates fail. The lift height check still applies.

With both fixes, all five bricks connected and passed the RGB prefix
check at a peak simulated load of 2.24 N. Independent final verification
measured a worst position error of 0.446 mm and a worst orientation error
of 1.144°, above the 1° limit. Both errors were on brick 5. Its residual
orientation was mostly tilt (1.143°) with 0.042° of yaw error. The RGB
prefix check compares position and yaw, which explains the different
outcomes. The staggered three-brick replay still
verified at 0.168 mm, 0.448°, and 2.24 N. These are focused simulation
replays with the paired wrist cameras.

### Measure settled tilt from RGB

Add `--measure-tilt` to the camera-guided runner to log an experimental
estimate after each accepted placement and at a final stability failure.
The fitter projects the known straight body edges and measures their
pixel distances from visible color boundaries. It solves for position,
yaw, pitch, and roll together. At least two fresh camera views must
contribute, all six parameters must be constrained by the observed
edges, and each contributing view must fit within 1 px RMS. The report
compares the RGB estimate with the simulator's plate-relative tilt.

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_assembly --visual-pickup --visual-align --pose-fit contour --measure-tilt --target "builds/live-vision/scan-x5f9_q3x/target.json" --images builds/wrist-replay/settled-tilt-five
```

The saved five-brick replay estimated **1.072°** of settled tilt on
brick 5 at the final check, compared with **1.143°** from MuJoCo at the
same checkpoint. The three-brick staggered replay fully verified, and
its largest final RGB tilt estimate was **0.533°**. Immediately after
brick 4 in the five-brick replay, the estimate was **1.079°** against
**0.954°** from MuJoCo. The observations distinguish these two final
replicas, but the brick 4 estimate would have tripped a strict RGB
1° threshold. This mode logs evidence to `replica-tilt-contour.json`
while the existing verification and seating logic continues to govern
motion.

### Expanded scan, pose and recovery checks

The live editor scans with overhead and two opposing oblique views by
default. Use `--camera-guided` to launch the RGB feedback controller
from an accepted target or `--no-third-view` to scan with two views.
YOLO proposes masks. Calibrated geometry
associates them and scores the visible foreground union across all views.
A conflicted scan withholds the target. The planner still chooses the
order and grip, and MuJoCo still checks contact, connection and stability.

The editor and assembly share one window. The scan preview opens in a
separate window with the captured RGB images and mask overlays. After planning,
the workcell camera pulls back and a display copy animates the scanned
bricks from top layer to bottom, ending at the real supply poses. The
controller starts from its ordinary initial physics state. The three
side panels switch from scan inputs to the two wrist cameras and the
automatic overhead view. Press **P** to pause or resume a build, **X**
to cancel, or **Back to design** after an attempt to return to the source.

The optional corner fit matches observed silhouette corners to nearby
projected corners of the 2×4 body. It uses calibrated PnP seeds and, when
enough common features are visible, a triangulated seed. Nonlinear
refinement weights pixel residuals with the rectifier's reprojection
and focal uncertainty and rejects views with excessive error. In
controlled tilted fixtures at 0° and 90°, position errors were about
0.05–0.06 mm. These fixtures supplied a nearby pose seed. The corner fit
can withhold on occlusion and its local uncertainty excludes feature
association errors. With `--measure-tilt`, both the edge and corner
estimates are recorded when available.

`--guard-tilt` is experimental. It stops before another placement when
both estimators agree beyond a 0.25° margin in two fresh captures. The
independent 1° final verification remains in effect inside that margin
or when the RGB evidence is incomplete. The staggered replay passed with
the guard enabled. The stop leaves seated joints engaged.

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_assembly --drop-demo
.\.venv\Scripts\python.exe -m simulation.vision_demo --scene bridge --stress lighting
```

Re-pick requires the detached brick to be seen in the pickup region at
two separate checkpoints. A physical drop was injected in simulation
with a 30 ms jaw torque. The 0° target re-picked and verified at
0.190 mm, 0.460°, and 2.20 N peak. A separate 90° run re-picked and then
stopped at seating. The lighting stress replay recovered the exact bridge
under a brightness gradient, color shift, blur and noise. A 40 ms timing
skew withheld it. Physical calibration, timing and camera transport remain
unmeasured.

| Evaluation | Correct or verified | Withheld or failed | Wrong layouts accepted |
| --- | ---: | ---: | ---: |
| Matched frozen scan, two views | 38/40 | 2 | 0 |
| Matched frozen scan, three views | 39/40 | 1 | 0 |
| Archived difficult assembly cases, paired wrist | 1/23 | 22 | — |
| New-family scan, three views | 7/8 | 1 | 0 |
| New-family end-to-end assembly | 1/8 | 7 | 0 |

The matched scan comparison used the same three-view scene files, taking
the first two views for the two-camera run. Median inference plus mask
transfer was 324 vs 535 ms, and median geometry time was 334 vs 961 ms.
The previous diagonal wrist rig verified 2/23 on the archived assembly
set. The paired rig recorded three insertion overloads and three
engagement failures. The remaining failures included alignment,
collisions, drops, RGB rejection, and final pose errors.
The held-brick estimator also tries calibrated camera pairs when the
combined outline fit fails. It rejects competing nearby poses that
disagree. Replaying both assembly sets with this fallback produced the
same pass counts.

The eight new-family scenes used seed 1837 and excluded exact grid targets
from the archived development and evaluation corpora. Their planned
families include offset crosses, offset bridges, staggered ends, and
offset turn towers. This is a small synthetic evaluation, with one
perception rejection and six assembly failures after accepted scans.
The saved reports are under `builds/wrist-replay` with the `phase4-`
prefix.

To replay the same 23 targets with the paired wrist controller:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.vision_run builds/vision-yolo-occlusion-v2/layout-frozen-background.json builds/wrist-replay/paired-repeat.json --cases-from builds/wrist-replay/frozen-23-low-wrist.json --visual-pickup --visual-align --pose-fit contour --workers 4
```

The output records the last phase, connections, contact peak, retries,
and final pose errors when available. Review the scan and assembly reports
separately. Use a new output path to preserve the archived run.

### Recover from a failed camera-guided placement

At a stationary alignment checkpoint the controller waits for two
additional RGB captures. If the evidence remains unusable while the
brick is held, it screens an unload and return to the original pickup
area in an independent copy of the current dynamics. It checks the
grip during transfer and releases the brick close to the table. A
successful return requires two fresh RGB observations before a re-pick.
For alignment or engagement faults it also screens the alternate grip
against the preserved prefix and the remaining planned paths, then
rehearses that replacement grip in the isolated dynamics.
In a staged alignment-fault replay the length grip exceeded 4 N in
rehearsal. The arm retained the width grip and verified at 0.176 mm,
0.203°, and 1.66 N in the live simulation.

An injected persistent alignment dropout exercised this path on a
single-brick build. It returned the brick to stock, re-picked it from
RGB, and verified at **0.181 mm**, **0.338°**, and **1.98 N** peak.
An empty-arm contact recovery and a collapsed-prefix repair also recheck
surviving supports from RGB before continuing.

```powershell
.\.venv\Scripts\python.exe -m simulation.vision_assembly --visual-pickup --visual-align --guard-seating
.\.venv\Scripts\python.exe -m simulation.vision_assembly --visual-pickup --visual-align --pose-fit contour --rework-top --target "builds/live-vision/scan-x5f9_q3x/target.json" --images builds/wrist-replay/rework-five
```

`--guard-seating` extends load-guided unloading to ordinary RGB
placements. The hard simulated seating stop remains **4 N**. A force
abort still terminates the press. Persistent contact or an obstructed
loaded retreat also stops the build.

`--rework-top` applies only to an isolated final pose failure with a
verified prefix below the newest brick. It recaptures RGB, screens a
small set of grips in a copy of the current workcell, and checks support
motion and tensile load during a short vertical pull. The simulated
stud clutch releases under load through the ordinary physics path.
If no motion passes, the live arm
halts and leaves the build in place. With `--images`, the
`recovery-checkpoint.json` report lists the independently verified
prefix and remaining target. It describes the paused state for inspection.
Both options can also be enabled with `simulation.live_vision --camera-guided`.

In the saved five-brick replay, the width-grip attempts could not secure
both sides of the top brick and the length-grip attempt moved a bottom
support in the copy. The live scene retained all five connections and
the report independently verified the first four bricks. No removal
motion passed screening for this layout.

### Resume a paused camera-guided build

In `simulation.live_vision --camera-guided`, recovery first tries to
keep the current assembly moving. When a detached-stock observation
fails, it clears the view, recaptures, and requires agreeing observations
before a re-pick. A connected brick with a missing RGB check stays in
place while the arm moves out of the way. If a route is rejected, the
planner can screen a different order for unfinished placements while
keeping the verified prefix. A guarded ordinary press backs off when
load rises before the studs engage. The simulated 4 N stop still
terminates the attempt.

The controller can screen staging an exposed loose or shifted brick.
It only chooses a connected brick for removal when it can preserve
the other placements and find fresh RGB evidence for the grasp.
Add `--spare-stock` to load a spare in a free stock slot. An unusable
brick must be clear of the build area before the controller can replace
it with that spare.

When automatic recovery runs out of options, the workcell enters
**Recovery paused**. Use **Move brick to stock** or **S** to simulate
an operator moving an eligible brick, then **Recheck and resume** or
**P** for fresh checks. If the checks still fail, the build stays
paused. **X** cancels. The scan folder's `recovery-checkpoint.json`
records the failure, last verified prefix and remaining placements.
Resume uses the current workcell while it is open. After timeout or
retry exhaustion, another attempt needs a changed stock pose, a newly
screened grip or order, or progress from staging or verifying a brick.
These are simulation recovery behaviors.

In the saved five-brick replay, the final pose check initially measured
0.446 mm and 1.144°. The simulated operator moved only the top brick
to stock. The controller verified the four-brick prefix again, then
re-picked, used the screened higher alignment view, and seated the top
brick. All five passed RGB verification at a 2.24 N peak load. The
independent pose check measured 0.280 mm and 1.485°. Every screened
removal moved the upper support in rehearsal, so the workcell paused
with all five bricks connected. This replay still exceeds the 1° limit.

### Press the high side before removing a brick

For an exposed tilted brick, recovery compares two fresh multi-view RGB
pose fits. It uses the estimated top plane to pick a high stud for the
fixed fingertip. The moving jaw stays open. A private MuJoCo trial
checks clearance, force, support motion and the settled result before
the live arm commits. The controller can try a second small press if
the first improves the pose and fresh RGB still shows a high side.

During this correction, the breakable stud model also uses the
horizontal rocking moment measured from fingertip contact. The
existing overlap and pressure checks still govern re-engagement. An
in-place press backs off at 3.2 N on the plate or 1 N on another brick.
The hard simulated stop remains 4 N.
Final verification still checks pose and connections independently.

In a controlled simulation fixture with a tilted engaged brick, the
RGB-guided press reduced the settled tilt from about 1.28° to 0.69°
at a peak of 1.17 N. The recovery tests also inject conflicting RGB
directions and an over-limit fingertip reading.

On the saved five-brick target, the cameras measured a 0.43 mm rise
across the top stud pattern. Every screened press moved the fourth
brick, with the support check triggering at fingertip loads from 0.06
to 0.37 N. The live controller withheld the press. The settled
top-brick angle was 1.144°, outside the 1° tolerance.

## Four-camera vision-only rehearsal

`--vision-only-seating` shares the overhead and opposing oblique views between scan and build, with a diagonal gripper-gap camera for close alignment. Tray clearance, measured jaw position and RGB lift replace direct stock pose and fingertip contact checks for pickup. After release, two fresh captures check pose, gaps and movement. The simulator keeps its 4 N abort independently of these decisions.

With the diagonal wrist view and a fixed-camera lateral cross-check, the crossed stack verified at 0.353 mm and 0.892° in simulation. The focused regressions enforce the four-camera limit and cover a blocked tray, an empty jaw, an unconfirmed lift and a short press retry. The [learning walkthrough](learning/walkthrough.md#phase-4--follow-rgb-into-a-robot-move) traces the stages; the [bench guide](hardware.md) covers camera replay and hardware checks.
