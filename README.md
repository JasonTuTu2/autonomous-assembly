# Autonomous LEGO assembly

Phase 1.1–1.2 • SO-101 follower on a fixed workbench, native Windows, Python 3.12.

## Run from the repository root in PowerShell

The local environment is already installed. On a fresh checkout run these once.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Start the viewer.

    .\.venv\Scripts\python.exe main.py

The arm starts paused. Focus the viewer and press **P** to start or pause.
Press **G** to alternate between jaw targets of 0.6 and 0 radians. While paused,
the command waits for the next physics step. Press **R** to reset and pause.
Close the window to quit. The other joints hold zero, so expect very little motion
until you try the jaw. Use these keys for the experiment instead of editing
state in the native viewer.

Run the headless tests.

    .\.venv\Scripts\python.exe -m pytest -q

## Follow one command

1. In main.py, G changes the desired angle in data.ctrl. The actual angle lives in data.qpos.
2. In simulation/environment.py, each step updates the available motor torque from measured speed.
3. MuJoCo computes actuator forces, gravity and contacts, then integrates motion over 1 ms.
4. After 16 steps the viewer synchronizes with the physics state. Slow rendering may slow wall-clock playback.

The XML defines rigid links (bodies), hinges (joints), shapes (geoms) and position servos
(actuators). Contacts are computed when collision shapes touch. The compiled MjModel
holds the design and parameters. MjData holds the changing state and measurements.
See the [MuJoCo Python guide](https://mujoco.readthedocs.io/en/stable/python.html).

[Model audit, decisions and progress](docs/model.md)
