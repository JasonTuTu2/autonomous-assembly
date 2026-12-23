"""Apply an external opening torque once. The controller receives no fault flag."""


def drop_demo(trial):
    d = trial.sim.data
    start = None
    for _ in trial.run():
        if start is None and trial.phase == "lift" and d.body("part0").xpos[2] > .01:
            start = d.time
            print("Demo | opening the jaw for 30 ms", flush=True)
        if start is not None:
            d.qfrc_applied[5] = .2 if d.time-start < .03 else 0.
        yield
