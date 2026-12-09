# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B108: asymptomatic infections that are never found (professor, 2026-12-09).

The professor asked what share of asymptomatic infections makes the hospital detection and the
other data fit, when asymptomatic people are found only at a health care visit for another
reason. B18 found every infection; P[214] turns on a switch under which an asymptomatic case
that no route finds is never confirmed:
  1 -- found by tracing or at a visit (the model's routes kept);
  2 -- found only at a visit (the professor's wording): tracing does not isolate it.
An undetected case spreads as before (its isolation day stays the end of its infectious
period), is left out of the confirmed-case statistics, and its contacts are not traced from it.
Vectors that end before P[214], or P[214] = 0, keep the model unchanged.
"""

import numpy as np
import pytest

from covsyn.model.data_synthesize import (
    UNDETECTED_ASYMPTOMATIC_INDEX,
    observed_runs,
    tracing_source_day,
    undetected_asymptomatic_mode,
)
from tests.test_hospital_visit_detection import FIELDS, course


def vector(mode):
    """A 215-long vector with the B108 switch at P[214]."""
    p = np.zeros(215)
    p[214] = mode
    return p


def test_the_switch_is_read_only_from_vectors_that_reach_p214():
    """Shorter vectors and 0 keep B18; 1 and 2 name the two modes."""
    assert UNDETECTED_ASYMPTOMATIC_INDEX == 214
    assert undetected_asymptomatic_mode(np.zeros(212)) is None
    assert undetected_asymptomatic_mode(vector(0)) is None
    assert undetected_asymptomatic_mode(vector(1)) == "traced"
    assert undetected_asymptomatic_mode(vector(2)) == "visit_only"


@pytest.mark.parametrize("bad", [0.5, 3, -1, np.nan])
def test_other_values_are_refused(bad):
    """Only 0, 1 and 2 are modes."""
    with pytest.raises(ValueError):
        undetected_asymptomatic_mode(vector(bad))


@pytest.mark.parametrize("seed", range(40))
def test_without_the_switch_every_case_is_detected(seed):
    """B18: every infection is found."""
    assert course(seed, asymptomatic_share=0.9).detected


@pytest.mark.parametrize("seed", range(40))
def test_traced_mode_changes_only_detection(seed):
    """Under 'traced' every date is as before; only an untraced asymptomatic case is lost."""
    old = course(seed, asymptomatic_share=0.9)
    new = course(seed, asymptomatic_share=0.9, undetected="traced")
    for f in FIELDS:
        assert np.array_equal(
            np.asarray(getattr(old, f)), np.asarray(getattr(new, f)), equal_nan=True
        ), f
    assert new.isolation_route == old.isolation_route
    assert new.detected == (old.isolation_route != "untraced")


@pytest.mark.parametrize("seed", range(40))
def test_symptomatic_cases_are_always_detected(seed):
    """The switch loses only asymptomatic cases."""
    c = course(seed, asymptomatic_share=0.0, undetected="visit_only")
    assert c.detected


@pytest.mark.parametrize("seed", range(40))
def test_traced_asymptomatic_case_is_found_under_traced_mode(seed):
    """Tracing still finds an asymptomatic case under mode 1."""
    c = course(seed, asymptomatic_share=1.0, source_confirmed_day=6.0, undetected="traced")
    if c.isolation_route == "traced":
        assert c.detected


@pytest.mark.parametrize("seed", range(40))
def test_visit_only_mode_ignores_tracing_for_asymptomatic_cases(seed):
    """Found only at a visit: otherwise it stays out until its infectious period ends."""
    c = course(
        seed,
        asymptomatic_share=1.0,
        source_confirmed_day=6.0,
        visits=(0.3, 0.3, 0.5, 0.5),
        undetected="visit_only",
    )
    assert c.isolation_route in ("visit", "untraced")
    assert c.detected == (c.isolation_route == "visit")
    if not c.detected:
        assert c.monitor_isolation_period == c.latent_period + c.infectious_period


@pytest.mark.parametrize("seed", range(40))
def test_visit_only_without_visits_finds_no_asymptomatic_case(seed):
    """Without visits mode 2 finds no asymptomatic case."""
    c = course(seed, asymptomatic_share=1.0, source_confirmed_day=6.0, undetected="visit_only")
    assert not c.detected


def test_contacts_are_not_traced_from_an_undetected_case():
    """An undetected infector gives its contacts no confirmation day to be traced from."""
    assert np.isnan(tracing_source_day({"positive_test_date": 9.0, "detected": False}))
    assert tracing_source_day({"positive_test_date": 9.0, "detected": True}) == 9.0
    assert tracing_source_day({"positive_test_date": 9.0}) == 9.0


def run(index_detected, others=(True,)):
    """A run whose index case is (not) detected."""
    cases = [{"detected": index_detected}] + [{"detected": d} for d in others]
    return {
        "course": cases,
        "contact": [{} for _ in cases],
        "social": [{} for _ in cases],
        "demo": [{} for _ in cases],
    }


def test_observed_runs_keep_runs_whose_index_case_was_found():
    """The checks keep the runs with a confirmed index case."""
    runs = [run(True, (True, False)), run(False), run(True)]
    kept = observed_runs(runs)
    assert len(kept) == 2
    assert all(r["course"][0]["detected"] for r in kept)


def test_observed_runs_leave_older_output_unchanged():
    """Records without the field predate the switch and stay as they are."""
    runs = [{"course": [{}], "contact": [{}], "social": [{}], "demo": [{}]}]
    assert observed_runs(runs) is runs


def test_observed_runs_of_nothing_found_is_empty():
    """No confirmed index case leaves nothing to judge."""
    assert observed_runs([run(False), run(False)]) == []
