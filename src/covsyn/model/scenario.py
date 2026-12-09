# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Model settings that are not calibrated parameters, shared by every entry point (B101).

A setting here changes the model itself, so the objective and the checklist must use the same
value: the pipeline passes it to every simulating command as a flag, the optimiser records it
in config.json, and each command writes it into its own output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# B101: 'model' draws every infectious period as before; 'shedding' replaces the post-onset
# infectious days of an ICU case by data_synthesize.SEVERE_POST_ONSET_GAMMA (van Kampen et al.
# 2021), cut at its death or closure.
ICU_INFECTIOUS_OPTIONS = ("model", "shedding")
DEFAULT_ICU_INFECTIOUS = "model"
FLAG = "--icu-infectious"


def checked_icu_infectious(value: str) -> str:
    """Return value after checking it is one of ICU_INFECTIOUS_OPTIONS.

    Raises:
        ValueError: Any other value.
    """
    if value not in ICU_INFECTIOUS_OPTIONS:
        raise ValueError(f"icu_infectious must be one of {ICU_INFECTIOUS_OPTIONS}, got {value!r}")
    return value


def add_icu_infectious_argument(parser: argparse.ArgumentParser) -> None:
    """Add --icu-infectious to a command's parser, defaulting to the model's own course."""
    parser.add_argument(
        FLAG,
        dest="icu_infectious",
        choices=ICU_INFECTIOUS_OPTIONS,
        default=DEFAULT_ICU_INFECTIOUS,
        help="B101: infectious period of ICU cases ('model', or 'shedding' as "
        "hospitalised patients shed infectious virus)",
    )


def cli_args(value: str) -> list[str]:
    """The flag for a command, or none for the default so default commands stay unchanged."""
    return [] if checked_icu_infectious(value) == DEFAULT_ICU_INFECTIOUS else [FLAG, value]


# B109 (2026-12-10): the hospital rules a calibration simulates under. 'b103' simulates the
# vector as given (a diagnostic run may append its own P[212..]); 'b109a' appends P[212..214] =
# (1, 2, 0) -- B104 weight 1, B109 revisits, B108 off -- to a 212-long vector of the v2 search
# box before every simulation, so the box, its warm starts and firefly_best.txt stay 212-long.
# Named, not free numbers, so a run's record maps to one rule (OpenAI review of 2026-12-10).
HOSPITAL_RULES_OPTIONS = ("b103", "b109a")
DEFAULT_HOSPITAL_RULES = "b103"
HOSPITAL_RULES_FLAG = "--hospital-rules"
HOSPITAL_RULES_TAILS = {"b109a": (1.0, 2.0, 0.0)}
HOSPITAL_RULES_LENGTH = 212  # the v2 search box (initial_population.CURRENT_VERSION 2)


def checked_hospital_rules(value) -> str:
    """Return value after checking it is one of HOSPITAL_RULES_OPTIONS.

    Raises:
        ValueError: Any other value.
    """
    if value not in HOSPITAL_RULES_OPTIONS:
        raise ValueError(f"hospital_rules must be one of {HOSPITAL_RULES_OPTIONS}, got {value!r}")
    return value


def with_hospital_rules(P, value: str) -> np.ndarray:
    """The vector to simulate under the hospital rules ``value``; P itself is not changed.

    Raises:
        ValueError: An unknown setting, or 'b109a' on a vector that is not 212 long (a v1
            vector, or one that already carries a tail).
    """
    tail = HOSPITAL_RULES_TAILS.get(checked_hospital_rules(value))
    P = np.asarray(P, dtype=float)
    if tail is None:
        return P
    if P.shape != (HOSPITAL_RULES_LENGTH,):
        raise ValueError(
            f"hospital_rules={value!r} needs a {HOSPITAL_RULES_LENGTH}-long vector "
            f"of the v2 search box, got shape {P.shape}"
        )
    return np.concatenate([P, tail])


def add_hospital_rules_argument(parser: argparse.ArgumentParser) -> None:
    """Add --hospital-rules to a command's parser; unset means the run's recorded setting."""
    parser.add_argument(
        HOSPITAL_RULES_FLAG,
        dest="hospital_rules",
        choices=HOSPITAL_RULES_OPTIONS,
        default=None,
        help="B109: hospital rules ('b103', or 'b109a': revisits before isolation); "
        "default: the run's recorded setting, else 'b103'",
    )


def hospital_rules_cli_args(value: str) -> list[str]:
    """The flag for a command, or none for the default so default commands stay unchanged."""
    if checked_hospital_rules(value) == DEFAULT_HOSPITAL_RULES:
        return []
    return [HOSPITAL_RULES_FLAG, value]


def recorded_hospital_rules(run_dir) -> str | None:
    """The setting a run recorded in its config.json; 'b103' if it has none; None without one.

    Raises:
        ValueError: The recorded value is unknown.
    """
    try:
        text = (Path(run_dir) / "config.json").read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    value = json.loads(text).get("settings", {}).get("hospital_rules", DEFAULT_HOSPITAL_RULES)
    return checked_hospital_rules(value)


def resolve_hospital_rules(given, run_dir) -> str:
    """The setting a command runs under: the run's record, or the flag if the run has none.

    Raises:
        ValueError: The flag contradicts the record, or either is unknown.
    """
    recorded = recorded_hospital_rules(run_dir)
    if given is None:
        return DEFAULT_HOSPITAL_RULES if recorded is None else recorded
    checked_hospital_rules(given)
    if recorded is not None and given != recorded:
        raise ValueError(f"{run_dir} was run with hospital_rules={recorded!r}, not {given!r}")
    return given
