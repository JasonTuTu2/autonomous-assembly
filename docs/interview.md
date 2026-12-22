# Interview practice

Answer each question aloud before opening the answer. Aim to explain one
engineering choice and one limitation in your own words.

## Phase 1

<details>
<summary>Why check velocity if the joint is already at its target?</summary>

A joint can pass through the desired angle at speed and overshoot. The
controller waits for both small position error and low speed.

</details>

<details>
<summary>What did comparing 50 forward-kinematics poses with MuJoCo prove?</summary>

The transform calculation agreed with MuJoCo for those configurations.
Both use the same geometry, so a shared link-length error could go unnoticed.

</details>

<details>
<summary>What does a failed inverse-kinematics solve tell you?</summary>

The solver found no acceptable pose from the attempted starting points
within its limits. Another seed or a different grasp might succeed.

</details>

## Phase 2

<details>
<summary>How could two bricks look stacked yet fail a lift?</summary>

Gravity can seat the top brick without enough sustained pressure to engage
the connection. Lift before and after pressing in the brick lab to test this.

</details>

<details>
<summary>Why can a bridge touch two supports but use only one new weld?</summary>

Both supports already connect through the baseplate. A second weld would
close a redundant constraint loop. Both surfaces can still carry contact
forces, and the model only approximates how they share load.

</details>

<details>
<summary>Would six successful demos prove the robot can plan an unfamiliar build?</summary>

All six used supplied orders. A planner would need to choose an order,
check intermediate stability and gripper clearance, then verify each result.

</details>
