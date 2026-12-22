# Task 10+F1, calibration run 1

- `firefly_best.txt`: the selected vector of production run 1 of Task 10 after the closure refit F1 (B110), 208 parameters (two identical rows). This is the main result of the thesis and preprint.
- Copied unchanged from `t10-f1/r1_fit/param/firefly_best.txt` on the compute Mac; SHA-256 `9668ea6fa21ac88c56dd4d1d19cc5b34ad0489cbe7dfe9d5d74c484798cefd24`.
- The refit changed only the shape and scale of the three closure distributions (P[46..48], P[52..57]); `covsyn-closure-refit` reproduces it from the Task 10 vector.

The simulation sets shared on 2026-12-17 (`covsyn-cheng2020-1000runs.tgz`, `covsyn-first-wave-feb7-400runs.tgz`) used this vector with the code of commit `04c7739` and random stream 300; each archive's `run_metadata.json` records the settings.
