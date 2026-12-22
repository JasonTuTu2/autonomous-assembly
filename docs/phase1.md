# Phase 1 engineering notes

## From a key press to a moving arm

MuJoCo compiles the official MJCF into MjModel. MjData carries changing angles,
velocities, contact information and actuator targets. In main.py each viewer
frame requests 16 steps of 1 ms. Pause stops integration. A slow computer may
play back more slowly than wall time.

1. **Joint control (1.3)**. robotics/controller.py reads qpos and qvel. A new
   command changes ctrl. The position servo produces torque approximately
   proportional to angle error, reduced by a term proportional to joint
   velocity. This derivative term damps oscillation. Torque saturation,
   gravity and friction can leave residual error. Completion requires less
   than 0.003 rad error and 0.02 rad/s speed, with 0.75 s settling allowance.
   During a grasp the jaw can be blocked, so we check finger contacts separately.
2. **Forward kinematics (1.4)**. In robotics/kinematics.py every 4×4 matrix
   stores a rotation and translation. Multiply the fixed link transform then
   the local hinge rotation in order from base to wrist. Append the site
   transform to predict gripperframe. The 50-pose comparison uses MuJoCo
   only as the reference for the computed pose. Both use the same model data.
3. **Inverse kinematics (1.5)**. SciPy least_squares estimates how small
   joint changes affect pose error using numerical derivatives (the Jacobian).
   It searches within the five joint bounds from up to three seeds. The arm
   supports a restricted family of vertical grasps. The solver targets the
   gripper body origin, with local −Z down. Angular residuals are multiplied by
   0.1 m to approximate displacement at a fingertip. Accept below 0.1 mm and
   0.002 rad. Failure means these attempts did not find a solution.
4. **Motion (1.6)**. The quintic blend 10u³ − 15u⁴ + 6u⁵ eases between targets
   with zero endpoint velocity and acceleration. Default command limits are
   1 rad/s and 4 rad/s². Cartesian moves solve IK at most 10 mm apart,
   interpolate joint angles with a cubic spline and stretch time to respect
   the sampled command limits. Actual speed depends on motor and contact forces.
   We sample the static robot and bench every 10 ms in isolated data plus
   the endpoint. Live contacts include the free block. These checks can miss
   between-sample collisions and do not predict a carried object's swept volume.
   X requests a position hold. It is not a physical emergency stop.
5. **Transfer (1.7)**. robotics/block.py reads the box position, approaches
   with a 7 mm lateral offset for the asymmetric fingers, descends, squeezes,
   lifts, traverses, lowers, opens and retracts. A free joint lets the block
   move under gravity, friction and contact. There is no weld or attachment.
   The box must contact both fingers at grip checkpoints, rise above 48 mm
   centre height and settle on the table within 3 mm of the requested centre.

## Measured trials

Same upright 16 × 36 × 26 mm, 12 g box, destination (210, −50) mm.
Speed is the requested Cartesian maximum. Torque is the simulated jaw cap.

| Start XY (mm) | Speed (mm/s) | Torque (N m) | Peak centre Z (mm) | Final 3D error (mm) |
|---|---:|---:|---:|---:|
| 200, 50 | 55 | 0.16 | 56.90 | 0.216 |
| 220, 35 | 75 | 0.19 | 56.89 | 0.146 |
| 190, 25 | 45 | 0.18 | 56.78 | 0.387 |

At (190, 25) mm and 45 mm/s, 0.055 and 0.14 N m failed the grip or lift
checks. Keep these cases to detect accidental changes in contact behavior.
The viewer also completed the default trial and reset via simulated key callbacks.

The free block scene assumes sliding friction 0.65, elliptic friction cones,
impratio 10 and compliant contacts. These are simulation choices. The fixed
finger initially tipped the block during descent. The offset was tuned on
this box. Neither these trials nor the deterministic error figures establish
real hardware accuracy, arbitrary grasp reliability or LEGO insertion capability.

Phase 1 baseline complete. Phase 2.1 begins with a separate 2×4 brick model.
