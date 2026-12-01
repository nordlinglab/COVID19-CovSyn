# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Model settings that are not calibrated parameters, shared by every entry point (B101).

A setting here changes the model itself, so the objective and the checklist must use the same
value: the pipeline passes it to every simulating command as a flag, the optimiser records it
in config.json, and each command writes it into its own output.
"""

from __future__ import annotations

import argparse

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
