# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Parameter vectors of the health care and asymptomatic sensitivity tests (B108, B109).

Each test starts from a calibrated 212-long vector of the visit variant (B103, closure times
refitted as B110) and appends the three switches P[212..214]: visit detection, the health care
revisit mode, and the asymptomatic ascertainment mode. The variants are those of the study
scripts of 2026-12-09 and 12-10 (archive tags archive/b108-asymptomatic-scan and
archive/b109-revisit-screens), so the ported commands give the same vectors:

- asymptomatic: tail (1, 0, mode); P[195], the asymptomatic share, optionally replaced (B108);
- revisit: tail (1, mode, 0), mode 0 (one encounter), 2 (revisits) or 3 (daily) (B109);
- attack-scale: the health care attack rates P[145:170] times a factor, capped at 1, under the
  revisit rule (B109 "attack rates x4");
- upper-bound: the health care contact rate P[21], the attack rates P[145:170], or both, at the
  search box's upper bound, under the revisit rule (B109).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BASE_LENGTH = 212  # the v2 search box (initial_population.CURRENT_VERSION 2)
ASYMPTOMATIC_SHARE = 195
HEALTH_CARE_CONTACTS = 21
HEALTH_CARE_ATTACK = slice(145, 170)
VISIT_DETECTION_ON = 1.0
REVISIT_RULE = 2.0  # P[213] = 2: a patient meets the contacts of an earlier visit again (B109 A)
VARIANTS = ("asymptomatic", "revisit", "attack-scale", "upper-bound")
UPPER_BOUND_TARGETS = ("contacts", "attack", "both")


def read_vector(path: Path) -> tuple[np.ndarray, float, float]:
    """Read the lowest-cost row of a firefly_best.txt, the row the simulator runs.

    data_synthesis_main.load_input_vector simulates the lowest-cost row, so a test vector built
    from another row would not be the vector its baseline checklist simulates; a tie goes to
    the first row, as with np.argmin.

    Args:
        path: A file whose rows are (row index, parameters..., cost).

    Returns:
        The parameters, the row index and the cost.
    """
    rows = np.loadtxt(path, ndmin=2)
    row = rows[np.argmin(rows[:, -1])]
    return row[1:-1].copy(), float(row[0]), float(row[-1])


def write_vector(path: Path, parameters: np.ndarray, index: float, cost: float) -> None:
    """Write one firefly_best.txt row, creating the directory; same format as the originals."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.concatenate([[index], parameters, [cost]])[None, :])


def variant(
    base: np.ndarray,
    name: str,
    *,
    mode: int = 0,
    share: float | None = None,
    scale: float = 1.0,
    which: str = "both",
    upper: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Return the 215-long vector of one sensitivity test, and a note for the log.

    Args:
        base: The calibrated 212-long vector.
        name: One of VARIANTS.
        mode: The asymptomatic mode (asymptomatic) or the revisit mode (revisit).
        share: The asymptomatic share for P[195]; None keeps the fitted one.
        scale: The factor for the health care attack rates (attack-scale).
        which: One of UPPER_BOUND_TARGETS (upper-bound).
        upper: The search box's upper bounds (upper-bound).

    Returns:
        The vector with its three switches, and a note ("capped N" for attack-scale).

    Raises:
        ValueError: A base that is not 212 long, an unknown variant or target, or upper-bound
            without the box.
    """
    p = np.asarray(base, dtype=float).copy()
    if p.shape != (BASE_LENGTH,):
        raise ValueError(f"the base vector must be {BASE_LENGTH} long, got {p.shape}")
    note = ""
    if name == "asymptomatic":
        if share is not None:
            p[ASYMPTOMATIC_SHARE] = share
        tail = (VISIT_DETECTION_ON, 0.0, float(mode))
    elif name == "revisit":
        tail = (VISIT_DETECTION_ON, float(mode), 0.0)
    elif name == "attack-scale":
        scaled = p[HEALTH_CARE_ATTACK] * scale
        note = f"capped {int((scaled > 1).sum())}"
        p[HEALTH_CARE_ATTACK] = np.minimum(scaled, 1.0)
        tail = (VISIT_DETECTION_ON, REVISIT_RULE, 0.0)
    elif name == "upper-bound":
        if which not in UPPER_BOUND_TARGETS:
            raise ValueError(f"which must be one of {UPPER_BOUND_TARGETS}, got {which!r}")
        if upper is None:
            raise ValueError("upper-bound needs the search box's upper bounds")
        if which in ("contacts", "both"):
            p[HEALTH_CARE_CONTACTS] = upper[HEALTH_CARE_CONTACTS]
        if which in ("attack", "both"):
            p[HEALTH_CARE_ATTACK] = upper[HEALTH_CARE_ATTACK]
        tail = (VISIT_DETECTION_ON, REVISIT_RULE, 0.0)
    else:
        raise ValueError(f"variant must be one of {VARIANTS}, got {name!r}")
    return np.concatenate([p, tail]), note
