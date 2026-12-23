"""Apply an external opening torque once. The controller receives no fault flag."""


def drop_demo(trial, *, spin=False):
    d = trial.sim.data
    start = None
    height = .03 if spin else .01
    for _ in trial.run():
        if start is None and trial.phase == "lift" and d.body("part0").xpos[2] > height:
            start = d.time
            print("Demo | opening the jaw for 30 ms", flush=True)
        if start is not None:
            elapsed = d.time-start
            d.qfrc_applied[5] = .2 if elapsed < .03 else 0.
            if spin:
                # Short external yaw moment once the brick clears both fingers.
                d.body("part0").xfrc_applied[5] = .00085 if .075 < elapsed < .085 else 0.
        yield
