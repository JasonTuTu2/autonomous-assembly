# Engineering decisions

## Phase 1 · What can the arm actually do?

**Keep the official follower geometry and tune the motors separately.**
The upstream model permits 3.35 N·m. We modelled a 6 V operating point
with about 1.62 N·m at stall and less torque at speed. Keeping the XML
intact makes changes easy to audit. The trade-off is that opening the XML
alone skips the Python limits. See the [model audit](../model.md).

**Restrict inverse kinematics to vertical grasps.** The jaw motor controls
opening, leaving five joints to position and orient the wrist. Restricting
the approach reduces the poses we need to solve. It also excludes useful
side grasps. Even a vertical target can be unreachable.

## Phase 2 · What makes a placement believable?

**Separate appearance from contact geometry.** A solid box would block
stud insertion. Hollow walls and segmented tubes leave room for studs.
Small clearances improve solver stability but affect how easily parts fit.
See [brick geometry](../bricks.md).

**Lock the measured pose after a press.** A conditional weld approximates
clutch without simulating flexing plastic. Preserving the measured offset
keeps small placement errors visible. Load thresholds need calibration.

**Correct slip before descent.** Reusing the planned wrist pose left over
1 mm of error in one trial. Reading the carried brick and its supports
improved alignment. Hardware will need a way to measure that drift.
