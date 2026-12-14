# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Adoption rules of the health care sensitivity tests, fixed in each plan before its run.

Two kinds of test, as in the study scripts of 2026-12-10 (archive tags
archive/b109-revisit-screens, archive/b109-r1-recalibration, archive/b112-option-b):

- boost (B109 attack rates x c, upper bounds): a change applied to all five visit-variant
  vectors is adopted when at least 4 of 5 reach the health care target, the five checklists
  together have at most one failure more than the revisit rule alone, and no run newly fails R
  or the offspring dispersion k. The target is hc >= 0.062 ("floor") or hc in 0.062-0.368 with
  the health care SAR in 0.395-1.86% ("both").
- rules (B109 A recalibration, B111 local adjustment, B112 option b): one vector is adopted when
  (1) health care infections per index case pass and reach 0.062, (2) it has no more failures
  than the main result N on the same stream, (3) it newly fails neither R nor k and (4) neither
  health care timing share, both compared with the unadjusted revisit-rule vector A0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HEALTH_CARE_INFECTIONS = "infections per index case, health_care"
HEALTH_CARE_SAR = "cumulative SAR per contact, health_care"
R_AND_K = ("R (mean offspring of an index case)", "offspring dispersion k")
EARLY_AND_LATE = (
    "health care contacts starting before day 4",
    "health care contacts starting 8+ days after onset",
)
HEALTH_CARE_FLOOR = 0.062  # the lower target for health care infections per index case
HEALTH_CARE_BAND = (0.062, 0.368)
HEALTH_CARE_SAR_BAND = (0.395, 1.86)  # percent
BOOST_CRITERIA = ("floor", "both")
BOOST_MIN_RUNS = 4
BOOST_MAX_EXTRA_FAILURES = 1

Checks = dict[str, dict[str, Any]]


def load_checks(path: Path) -> Checks:
    """Read a verify_phase_d checks.json as item name -> check."""
    return {x["name"]: x for x in json.loads(Path(path).read_text())["checks"]}


def failures(g: Checks) -> set[str]:
    """The items that failed (ok False; an item within noise, ok None, has not)."""
    return {n for n, x in g.items() if x.get("ok") is False}


@dataclass(frozen=True)
class BoostVerdict:
    """The outcome of a change applied to every run."""

    passed: int
    fails: int
    base_fails: int
    new_r_or_k: list[str]
    adopted: bool


def reaches_target(g: Checks, criterion: str) -> bool:
    """Whether one checklist meets the health care target of a boost test."""
    hc = g[HEALTH_CARE_INFECTIONS]["value"]
    if criterion == "floor":
        return hc >= HEALTH_CARE_FLOOR
    sar = g[HEALTH_CARE_SAR]["value"]
    return (
        HEALTH_CARE_BAND[0] <= hc <= HEALTH_CARE_BAND[1]
        and HEALTH_CARE_SAR_BAND[0] <= sar <= HEALTH_CARE_SAR_BAND[1]
    )


def boost_verdict(test: dict[int, Checks], base: dict[int, Checks], criterion: str) -> BoostVerdict:
    """Judge a change applied to each run against the revisit rule alone.

    Args:
        test: Checklist by run number with the change.
        base: Checklist by run number under the revisit rule alone.
        criterion: "floor" or "both" (see the module docstring).

    Returns:
        The counts and whether the change is adopted.

    Raises:
        ValueError: An unknown criterion.
    """
    if criterion not in BOOST_CRITERIA:
        raise ValueError(f"criterion must be one of {BOOST_CRITERIA}, got {criterion!r}")
    passed = sum(reaches_target(g, criterion) for g in test.values())
    total = sum(len(failures(g)) for g in test.values())
    base_total = sum(len(failures(g)) for g in base.values())
    new = [
        f"r{r} {n}"
        for r, g in sorted(test.items())
        for n in R_AND_K
        if n in failures(g) and n not in failures(base[r])
    ]
    adopted = (
        passed >= BOOST_MIN_RUNS
        and total - base_total <= BOOST_MAX_EXTRA_FAILURES
        and not new
    )
    return BoostVerdict(passed, total, base_total, new, adopted)


@dataclass(frozen=True)
class RulesVerdict:
    """The four rules of a recalibration or adjustment, and the outcome."""

    rules: tuple[bool, bool, bool, bool]
    adopted: bool


def rules_verdict(
    test: Checks, main: Checks, unadjusted: Checks, require_pass: bool = False
) -> RulesVerdict:
    """Judge one vector by the four rules of its plan.

    Args:
        test: The checklist of the recalibrated or adjusted vector.
        main: The main result N on the same stream.
        unadjusted: The revisit-rule vector A0 before recalibration, on the same stream.
        require_pass: Rule 1 needs the item to pass outright (B112), not only within noise
            (B109 A, B111).

    Returns:
        The four rules and whether all hold.
    """
    hc = test[HEALTH_CARE_INFECTIONS]
    judged = hc.get("ok") is True if require_pass else hc.get("ok") is not False
    rule1 = judged and hc["value"] >= HEALTH_CARE_FLOOR
    rule2 = len(failures(test)) <= len(failures(main))
    base = failures(unadjusted)
    rule3 = not [n for n in R_AND_K if n in failures(test) and n not in base]
    rule4 = not [n for n in EARLY_AND_LATE if n not in base and n in failures(test)]
    rules = (rule1, rule2, rule3, rule4)
    return RulesVerdict(rules, all(rules))
