# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Whether the objective charges the health care group's Cheng 2020 per-contact attack rates (B112).

The Cheng term of fast_cost._cost fits each group's six day-binned attack rates, weighted by
norm_weights. Under B109 A the health care group of that term and the health care infections
per index case (B37) pulled the search in opposite directions: raising health care
transmission to reach 0.06 infections per case cost as much in the per-contact term as it saved,
and the r1 calibration cut health care contacts instead, as E56 did before B37. B37 already
charges the health care level as infections per index case for that reason; 'omitted' carries
it to this term, as a sensitivity analysis (OpenAI review of 2026-12-10 1215).

'omitted' zeroes the health care row of norm_weights, which nothing but this term reads, so
the household and others groups and their normalisation by the global maximum attack rate
stay exactly as they were. Health care is then held by its infections per index case, its
contact-count term, the B76 contact floor and the early and late timing shares.

Like the model settings in covsyn.model.scenario, the optimiser records it in config.json and
a resumed or downstream command takes the record and refuses a flag that contradicts it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OPTIONS = ("charged", "omitted")
DEFAULT = "charged"
FLAG = "--cheng-health-care-attack"
KEY = "cheng_health_care_attack"
HEALTH_CARE_GROUP = 1  # fast_cost.CHENG_GROUPS: household, health care, others
GROUPS, BINS = 3, 6


def checked(value) -> str:
    """Return value after checking it is one of OPTIONS.

    Raises:
        ValueError: Any other value.
    """
    if value not in OPTIONS:
        raise ValueError(f"{KEY} must be one of {OPTIONS}, got {value!r}")
    return value


def cheng_inputs(contact, attack, norm_weights, value: str) -> tuple[np.ndarray, ...]:
    """Copies of the Cheng contact counts, attack rates and bin weights the objective uses.

    Raises:
        ValueError: An unknown setting, or weights that are not three groups of six bins.
    """
    checked(value)
    weights = np.array(norm_weights, dtype=float)
    if weights.shape != (GROUPS, BINS):
        raise ValueError(f"norm_weights must be {GROUPS} groups x {BINS} bins, got {weights.shape}")
    if value == "omitted":
        weights[HEALTH_CARE_GROUP] = 0.0
    return np.array(contact, dtype=float), np.array(attack, dtype=float), weights


def add_argument(parser: argparse.ArgumentParser) -> None:
    """Add the flag to a command's parser; unset means the run's recorded setting."""
    parser.add_argument(
        FLAG,
        dest=KEY,
        choices=OPTIONS,
        default=None,
        help="B112: whether the Cheng per-contact attack-rate term charges the health care "
        "group; default: the run's recorded setting, else 'charged'",
    )


def cli_args(value: str) -> list[str]:
    """The flag for a command, or none for the default so default commands stay unchanged."""
    if checked(value) == DEFAULT:
        return []
    return [FLAG, value]


def recorded(run_dir) -> str | None:
    """The setting a run recorded in its config.json; 'charged' if it has none; None without one.

    Raises:
        ValueError: The recorded value is unknown.
    """
    try:
        text = (Path(run_dir) / "config.json").read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    return checked(json.loads(text).get("settings", {}).get(KEY, DEFAULT))


def resolve(given, run_dir) -> str:
    """The setting a command runs under: the run's record, or the flag if the run has none.

    Raises:
        ValueError: The flag contradicts the record, or either is unknown.
    """
    record = recorded(run_dir)
    if given is None:
        return DEFAULT if record is None else record
    checked(given)
    if record is not None and given != record:
        raise ValueError(f"{run_dir} was run with {KEY}={record!r}, not {given!r}")
    return given
