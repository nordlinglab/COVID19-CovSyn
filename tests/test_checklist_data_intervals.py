# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""The severity and case-age targets are the 95% intervals of the Taiwan data (2026-12-20).

Their earlier widths (9-17%, 7-19%, 0.7-2% and 33-42 years) had no recorded derivation; the
user decided to replace them with the intervals the Taiwan case records give.
"""

import csv
from pathlib import Path

import numpy as np
import pytest

from covsyn.validation import verify_phase_d as vpd

TIMELINE = Path(__file__).resolve().parents[1] / "validation_reference" / "taiwan_case_timeline.csv"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("symptomatic to ICU", (9.72, 15.99)),  # 58 of 460
        ("ICU to death", (4.99, 23.30)),  # 7 of 58
        ("case fatality", (0.49, 2.48)),  # 7 of 578
    ],
)
def test_a_severity_target_is_the_exact_interval_of_the_taiwan_share(name, expected):
    """Each severity target is the Clopper-Pearson interval of the Taiwan count."""
    assert vpd.SEVERITY_TARGETS[name] == pytest.approx(expected, abs=0.005)


def test_the_case_age_target_is_the_95_interval_of_the_taiwan_mean():
    """The age target is the normal 95% interval of the first-wave mean age, in whole years."""
    with TIMELINE.open(newline="") as f:
        ages = np.array(
            [
                float(r["age_band_midpoint"]) - 0.5  # whole-year mean of the band
                for r in csv.DictReader(f)
                if r["dataset"] == "first_wave_2020" and r["age_band_midpoint"]
            ]
        )
    half = 1.96 * ages.std(ddof=1) / np.sqrt(len(ages))
    assert vpd.MEAN_CASE_AGE_TARGET == pytest.approx(
        (ages.mean() - half, ages.mean() + half), abs=0.005
    )


def test_an_empty_count_has_no_interval():
    """A total of zero gives no proportion."""
    with pytest.raises(ValueError):
        vpd.exact_binomial_interval(0, 0)


def test_a_zero_count_starts_at_zero_and_a_full_count_ends_at_100():
    """The interval stays inside 0-100% at both ends."""
    assert vpd.exact_binomial_interval(0, 10)[0] == 0.0
    assert vpd.exact_binomial_interval(10, 10)[1] == 100.0


def test_a_large_total_gives_a_narrow_interval():
    """With a million trials the interval is within 0.1 percentage points of the share."""
    lo, hi = vpd.exact_binomial_interval(120_000, 1_000_000)
    assert 11.9 < lo < 12.0 < hi < 12.1


def test_a_count_above_its_total_is_rejected():
    """A count larger than its total is invalid input."""
    with pytest.raises(ValueError):
        vpd.exact_binomial_interval(5, 4)
