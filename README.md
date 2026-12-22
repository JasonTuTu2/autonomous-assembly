# Autonomous LEGO assembly

SO-101 follower • Native Windows, Python 3.12 and MuJoCo.

## Phase 2 brick contact lab

    .\.venv\Scripts\python.exe main.py --bricks

Wait for the top brick to settle. Tap **6** to press, **7** to lift and
**8** to pull apart. Wait for each motion to finish. **9** cycles through
four placements and **0** resets the current one. The viewer runs in slow
motion. See [brick physics and test results](docs/bricks.md).

## Watch the block transfer

From the repository root in PowerShell, run

    .\.venv\Scripts\python.exe main.py --block

Focus the viewer and press **P**. The arm picks up a loose red box and moves
it across the bench. Watch the terminal for each stage and the measured final
error. Press **R** then **P** to replay. Close the window to quit.

## Drive the arm manually

    .\.venv\Scripts\python.exe main.py

| Key | Action |
|---|---|
| P | Run or pause either mode |
| R | Reset and pause |
| X | Cancel the move and hold measured angles. Reset to restart a trial |
| 1 2 3 4 5 | Add 5° to pan, lift, elbow flex, wrist flex or wrist roll |
| A S D F J | Subtract 5° from the corresponding joint |
| G | Toggle jaw between 0 and 0.6 rad |
| H | Return all six targets to zero |

Manual commands replace the previous command. Let each move settle first.
The zero pose is a simulation reference, not a hardware homing procedure.

## Install and test

The project environment is already installed locally. For a fresh checkout use

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Run the headless suite with

    .\.venv\Scripts\python.exe -m pytest -q

[Model audit](docs/model.md) · [Phase 1 walkthrough and results](docs/phase1.md) ·
[MuJoCo Python guide](https://mujoco.readthedocs.io/en/stable/python.html)
