# Development journal

## Phase 1 · The block tipped before the jaw closed

The first transfer finished 2.89 mm from the target, inside the 3 mm
acceptance limit. Watching the descent revealed that the fixed finger
had already nudged the block. A 7 mm approach offset reduced the error
to 0.22 mm in the default trial.

A passing endpoint check can hide an approach problem.
Follow the block through [the transfer test](../../tests/test_block.py).

## Phase 2 · The contact solver did unnecessary work

Two aligned bricks generated 320 resting contacts. The underside tube rims
were touching the same flat surface as the walls. Raising only the collision
rims by 0.08 mm left the walls carrying the load and reduced the count to 32.
The [connection tests](../../tests/test_connections.py) exercise lift and
separation at three timesteps.

## Phase 2 · A successful press still led to a collision

Opening the jaw fully after insertion hit a neighbouring stud. The arm now
opens to 0.09 rad, shifts sideways 1 mm to clear the fixed finger and retracts.
The [assembly tests](../../tests/test_assembly.py) check the build after retraction.

The stack and tower each exceeded 1° of orientation error.
Both passed the Phase 2 limit of 1.5°. Keep these cases when evaluating
the tighter Phase 3 target.
