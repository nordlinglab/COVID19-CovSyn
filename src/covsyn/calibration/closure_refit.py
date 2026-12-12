# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Refit only the three case-closure distributions of calibrated vectors (B110, Task 10 + F1).

The closure times (confirmation to closure with and without symptoms, ICU to closure) do not
affect transmission, but some calibrated vectors fall outside their ranges (E91-E93). For each
vector this bisects, for 10 steps, how far each closure Gamma's shape and scale move together
along t in [-1, 1]: t > 0 towards the upper bounds (9, 6), t < 0 towards the lower bounds
(1, 0.8). The targets are the centres of the E91-E93 ranges, 24.0 days without symptoms, 27.0
with symptoms and 36.5 from intensive care, measured on 3,000 index cases with seeds 8e8 + i, a
block no other check uses. The locations and every other parameter stay unchanged.

The procedure is the one fixed before fitting in covid19-research build/t10-f1-20261209/lock.md
and first run there as closure_fit.py v2; this module is that script, unchanged in what it
computes, so that the published refitted vectors can be reproduced from the package.

Usage (CovSyn root, after uv sync):
    uv run covsyn-closure-refit OUT_DIR WORKERS VECTOR [VECTOR ...]

Each VECTOR is a firefly_best.txt; the refitted copy of the N-th is written to
OUT_DIR/rN_fit/param/firefly_best.txt with the same rows and first and last columns.
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from covsyn.calibration import cheng_recording as cr

SEED0, N, STEPS = 800_000_000, 3000, 10
# Group -> (index of the Gamma shape, target mean in days); the scale is the next index.
TARGET = {"asym": (46, 24.0), "sym": (52, 27.0), "icu": (55, 36.5)}
LOWER, UPPER = (1.0, 0.8), (9.0, 6.0)
LO, HI = -1.0, 1.0

DEMO = None


def place(P: np.ndarray, base: np.ndarray, k: int, t: float) -> None:
    """Move P[k] (shape) and P[k + 1] (scale) from base the fraction |t| towards a bound.

    Args:
        P: The vector to change in place.
        base: The calibrated vector the line starts from.
        k: Index of the shape.
        t: Position on the line, -1 at LOWER, 0 at base, 1 at UPPER.

    Raises:
        ValueError: t outside [-1, 1] or not a number.
    """
    if not LO <= t <= HI:
        raise ValueError(f"t = {t} is outside [{LO}, {HI}]")
    end = UPPER if t >= 0 else LOWER
    for j in range(2):
        P[k + j] = base[k + j] + abs(t) * (end[j] - base[k + j])


def bisect(lo: float, hi: float, t: float, measured: float, target: float) -> tuple[float, float]:
    """The next bracket: a mean below the target needs a longer closure, so lo moves up to t."""
    return (t, hi) if measured < target else (lo, t)


def read_parameters(path: Path) -> np.ndarray:
    """The parameter vector of a firefly_best.txt: the first row without its first and last column.

    Raises:
        ValueError: The file holds no row.
    """
    row = np.loadtxt(path, ndmin=2)
    if row.size == 0:
        raise ValueError(f"{path} holds no vector")
    return row[0, 1:-1].copy()


def write_fit(out: Path, r: int, source: Path, P: np.ndarray) -> Path:
    """Write source with its first row's parameters set to P, to rN_fit/param/."""
    fit = np.loadtxt(source, ndmin=2)
    fit[0, 1:-1] = P
    d = Path(out) / f"r{r}_fit" / "param"
    d.mkdir(parents=True, exist_ok=True)
    np.savetxt(d / "firefly_best.txt", fit)
    return d / "firefly_best.txt"


def _init() -> None:
    global DEMO
    with open("variable/demographic_parameters.pkl", "rb") as f:
        DEMO = pickle.load(f)


def _one(args):
    seed, P = args
    (_, _, courses, _), _ = cr.simulate(seed, P, copy.deepcopy(DEMO))
    c = courses[0]
    conf, rec, icu = c["positive_test_date"], c["date_of_recovery"], c["date_of_critically_ill"]
    onset = c["incubation_period"]
    asym = onset is None or np.isnan(onset)
    return (
        asym,
        np.isfinite(icu),
        rec - conf if np.isfinite(rec) else np.nan,
        rec - icu if np.isfinite(icu) and np.isfinite(rec) else np.nan,
    )


def measure(pool, P: np.ndarray) -> dict[str, float]:
    """Mean closure times of the N index cases simulated with P."""
    rows = list(pool.map(_one, [(SEED0 + j, P) for j in range(N)], chunksize=20))
    a = np.array([r[0] for r in rows])
    i = np.array([r[1] for r in rows])
    cl = np.array([r[2] for r in rows], float)
    ic = np.array([r[3] for r in rows], float)
    return {
        "asym": float(np.nanmean(cl[a])),
        "sym": float(np.nanmean(cl[~a])),
        "icu": float(np.nanmean(ic[i])),
    }


def refit(pool, P: np.ndarray, label: str) -> np.ndarray:
    """Bisect the three closure lines of P for STEPS steps and return the refitted vector."""
    base = P.copy()
    P = P.copy()
    lo = {g: LO for g in TARGET}
    hi = {g: HI for g in TARGET}
    tt = {}
    for step in range(STEPS):
        for g, (k, _) in TARGET.items():
            tt[g] = (lo[g] + hi[g]) / 2
            place(P, base, k, tt[g])
        m = measure(pool, P)
        for g, (_, target) in TARGET.items():
            lo[g], hi[g] = bisect(lo[g], hi[g], tt[g], m[g], target)
        print(
            f"{label} step {step}",
            json.dumps({g: round(v, 2) for g, v in m.items()}),
            {g: (round(P[k], 2), round(P[k + 1], 2)) for g, (k, _) in TARGET.items()},
            flush=True,
        )
    return P


def main(argv: list[str] | None = None) -> None:
    """Refit every vector given and write the results under OUT_DIR."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("workers", type=int)
    parser.add_argument("vectors", type=Path, nargs="+")
    args = parser.parse_args(argv)
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        for r, path in enumerate(args.vectors, 1):
            P = refit(pool, read_parameters(path), f"r{r}")
            write_fit(args.out_dir, r, path, P)
            print(f"r{r} FIT.DONE", flush=True)
    print("CLOSURE_FIT.ALL.DONE", flush=True)


if __name__ == "__main__":
    main()
