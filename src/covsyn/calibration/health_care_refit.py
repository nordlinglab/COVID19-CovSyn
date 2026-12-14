# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B111: local health care adjustment of a calibration under the revisit rule.

From the calibration's selected vector V0, three knobs move the health care parameters on a
grid of 0, 0.5 and 1: a moves the contact rate P[21] towards its upper bound, b the day-wise
attack rates P[145:165] towards theirs, and c the late attack rates P[165:170] towards their
lower bounds. Each of the 27 points is scored by the objective, under hospital_rules "b109a", on
blocks FIRST..FIRST+4 of stream 252 (S = 3,000), and the point with the lowest mean is written.

Ported on 2026-12-14 from the study script hc_refit.py of 2026-12-10 (archive tag
archive/b109-r1-recalibration); the computation is unchanged.

Usage (CovSyn root, after uv sync):
    uv run covsyn-health-care-refit RUN_DIR OUT FIRST [--workers 20]

RUN_DIR is a finished covsyn-pipeline run; OUT gets grid.csv (every point's block costs) and
param/firefly_best.txt (row index 0, the 212 parameters, the mean cost).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import itertools
import pickle
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

STREAM, BLOCKS, S, LEVELS = 252, 5, 3000, (0.0, 0.5, 1.0)
LENGTH = 212
CONTACTS, DAY_RATES, LATE_RATES = 21, slice(145, 165), slice(165, 170)


def grid_point(v0: np.ndarray, lo: np.ndarray, hi: np.ndarray, a: float, b: float,
               c: float) -> np.ndarray:
    """The vector at knob levels (a, b, c).

    Raises:
        ValueError: A vector that is not 212 long.
    """
    if np.shape(v0) != (LENGTH,):
        raise ValueError(f"the vector must be {LENGTH} long, got {np.shape(v0)}")
    v = v0.copy()
    v[CONTACTS] = v0[CONTACTS] + a * (hi[CONTACTS] - v0[CONTACTS])
    v[DAY_RATES] = v0[DAY_RATES] + b * (hi[DAY_RATES] - v0[DAY_RATES])
    v[LATE_RATES] = v0[LATE_RATES] + c * (lo[LATE_RATES] - v0[LATE_RATES])
    return v


def grid() -> Iterator[tuple[float, float, float]]:
    """The 27 knob levels, a slowest."""
    return itertools.product(LEVELS, repeat=3)


def best(means: Sequence[float]) -> tuple[int, int]:
    """Indices of the lowest mean and of the runner-up; a tie goes to the earlier point.

    Raises:
        ValueError: No points.
    """
    if not means:
        raise ValueError("no grid points")
    order = sorted(range(len(means)), key=lambda i: (means[i], i))
    return order[0], order[1] if len(order) > 1 else order[0]


def check_run_settings(run: Path) -> None:
    """Refuse a calibration whose objective differs from the one the grid is scored with.

    The grid is scored under hospital_rules "b109a", the model's ICU rule and the charged Cheng
    health care attack-rate term, as in B111; a run recorded with other settings would be
    adjusted against another objective than the one it was calibrated to.

    Raises:
        ValueError: The run's recorded settings differ.
    """
    from covsyn.calibration import cheng_attack_setting
    from covsyn.calibration.firefly_optimizer import recorded_icu_infectious
    from covsyn.model import scenario

    recorded = {
        "hospital_rules": scenario.resolve_hospital_rules(None, run),
        "icu_infectious": recorded_icu_infectious(run),
        "cheng_health_care_attack": cheng_attack_setting.resolve(None, run),
    }
    expected = {"hospital_rules": "b109a", "icu_infectious": "model",
                "cheng_health_care_attack": cheng_attack_setting.DEFAULT}
    if recorded != expected:
        raise ValueError(f"{run} was calibrated with settings {recorded}, not {expected}")


def main(argv: list[str] | None = None) -> None:
    """Entry point of covsyn-health-care-refit."""
    from covsyn.calibration import fast_cost
    from covsyn.calibration.revalidation import validation_seed_blocks

    p = argparse.ArgumentParser(prog="covsyn-health-care-refit", description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("first", type=int, help="first validation block of stream 252")
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args(argv)
    check_run_settings(args.run)
    rows = np.loadtxt(args.run / "selected" / "firefly_best.txt", ndmin=2)
    v0 = rows[np.argmin(rows[:, -1]), 1:-1]
    lo, hi = np.loadtxt(args.run / "selected" / "bound.txt")
    if v0.shape != (LENGTH,) or lo.shape != (LENGTH,):
        raise ValueError(f"{args.run} is not a {LENGTH}-long calibration")
    with open("variable/demographic_parameters.pkl", "rb") as f:
        demo = pickle.load(f)
    with open("variable/processed_contact_tracing_data.pkl", "rb") as f:
        ct = pickle.load(f)
    cheng = (ct["Cheng_contact_array"], ct["Cheng_attack_rate"], ct["norm_weights"])
    columns = np.load("variable/Taiwan_data_matrix.npy").shape[1]
    seeds = validation_seed_blocks(args.first + BLOCKS, S, STREAM)[args.first:]
    args.out.mkdir(parents=True, exist_ok=True)
    results: list[tuple[float, tuple[float, float, float], np.ndarray]] = []
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, initializer=fast_cost.init_worker,
            initargs=(demo, columns, False, None, None, None, None, "model", "b109a")) as pool, \
            open(args.out / "grid.csv", "w", newline="") as f:
        writer = csv.writer(f)
        blocks_header = [f"block_{args.first + i}" for i in range(BLOCKS)]
        writer.writerow(["a", "b", "c", "mean", *blocks_header])
        for a, b, c in grid():
            v = grid_point(v0, lo, hi, a, b, c)
            costs = [fast_cost.cost_function(v, demo, pool, *cheng, seed_offset=s.start,
                                             simulations=S) for s in seeds]
            results.append((float(np.mean(costs)), (a, b, c), v))
            writer.writerow([a, b, c, results[-1][0], *costs])
            f.flush()
            print(f"a {a} b {b} c {c}: mean {results[-1][0]:.3f}", flush=True)
    first, second = best([r[0] for r in results])
    cost, knobs, vector = results[first]
    blocks = np.loadtxt(args.out / "grid.csv", delimiter=",", skiprows=1)[:, 4:]
    for label, j in (("V0", 0), ("runner-up", second)):
        d = blocks[first] - blocks[j]
        print(f"H0 - {label}: mean {d.mean():.3f}, paired SE {d.std(ddof=1) / np.sqrt(len(d)):.3f}",
              flush=True)
    (args.out / "param").mkdir(exist_ok=True)
    np.savetxt(args.out / "param" / "firefly_best.txt",
               np.concatenate(([0.0], vector, [cost]))[None], fmt="%.10g")
    print(f"H0: a {knobs[0]} b {knobs[1]} c {knobs[2]}, mean {cost:.3f}", flush=True)


if __name__ == "__main__":
    main()
