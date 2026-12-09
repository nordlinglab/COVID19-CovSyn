# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B103: detection during a health care visit for other reasons (professor, 2026-12-07).

A case visits a health care facility on any day, before onset (other reasons, P[208]) or after
it (illness, P[209]); a visit while the case is detectable finds the infection with
probability P[210] before onset or when asymptomatic and P[211] after onset. Isolation is the
earliest of that detection, the case's own confirmation, tracing and intensive care. The
health care contacts before isolation are met on the visit days. Vectors that end before
P[208] keep the model unchanged.
"""

import random

import numpy as np
import pytest

from covsyn.model.data_synthesize import (
    HOSPITAL_VISIT_FIRST_INDEX,
    Draw_course_of_disease_data,
    assign_health_care_days,
    hospital_visit_parameters,
)

FIELDS = (
    "latent_period",
    "incubation_period",
    "monitor_isolation_period",
    "positive_test_date",
    "date_of_critically_ill",
    "date_of_death",
    "date_of_recovery",
)


def course(seed, visits=None, asymptomatic_share=0.1, source_confirmed_day=np.nan, undetected=None):
    """A course drawn under fixed seeds, with or without the visit mechanism."""
    np.random.seed(seed)
    random.seed(seed)
    c = Draw_course_of_disease_data(
        5,
        {"latent_period_shape": 4.0, "latent_period_scale": 1.0},
        {"infectious_period_shape": 4.0, "infectious_period_scale": 1.0},
        {"incubation_period_shape": 4.0, "incubation_period_scale": 1.3},
        {
            "symptom_to_confirmed_shape": 2.0,
            "symptom_to_confirmed_scale": 3.0,
            "symptom_to_confirmed_loc": 0.0,
        },
        {
            "asymptomatic_to_recovered_shape": 2.0,
            "asymptomatic_to_recovered_scale": 5.0,
            "asymptomatic_to_recovered_loc": 0.0,
        },
        {
            "symptomatic_to_critically_ill_shape": 2.0,
            "symptomatic_to_critically_ill_scale": 3.0,
            "symptomatic_to_critically_ill_loc": 0.0,
        },
        {
            "symptomatic_to_recovered_shape": 2.0,
            "symptomatic_to_recovered_scale": 8.0,
            "symptomatic_to_recovered_loc": 0.0,
        },
        {
            "critically_ill_to_recovered_shape": 2.0,
            "critically_ill_to_recovered_scale": 8.0,
            "critically_ill_to_recovered_loc": 0.0,
        },
        {"infection_to_death_shape": 2.0, "infection_to_death_scale": 10.0},
        {
            "negative_to_confirmed_shape": 2.0,
            "negative_to_confirmed_scale": 3.0,
            "negative_to_confirmed_loc": 0.0,
        },
        0.0,
        [asymptomatic_share, 0.95, 0.8],
        age=40,
        source_confirmed_day=source_confirmed_day,
        hospital_visits=visits,
        visit_rng=None if visits is None else np.random.default_rng([seed, 208]),
        undetected_asymptomatic=undetected,
    )
    c.draw_course_of_disease()
    return c


def test_parameters_are_read_only_from_vectors_that_reach_p211():
    """A 208-long vector (Task 10, B101) keeps the old model; a 212-long one has the four."""
    assert HOSPITAL_VISIT_FIRST_INDEX == 208
    assert hospital_visit_parameters(np.zeros(208)) is None
    p = np.zeros(212)
    p[208:212] = [0.04, 0.5, 0.1, 0.3]
    assert hospital_visit_parameters(p) == (0.04, 0.5, 0.1, 0.3)


@pytest.mark.parametrize("bad", [-0.1, 1.5, np.nan])
def test_a_probability_outside_0_1_is_refused(bad):
    """Negative, above 1 and NaN are refused."""
    p = np.zeros(212)
    p[208:212] = [0.04, 0.5, 0.1, 0.3]
    p[210] = bad
    with pytest.raises(ValueError):
        hospital_visit_parameters(p)


def test_without_visits_the_course_has_no_visit_record():
    """The model before B103 records no visit."""
    c = course(3)
    assert c.visit_days == []
    assert c.isolation_route in ("symptom", "traced", "untraced", "critical")


@pytest.mark.parametrize("seed", range(20))
def test_visits_that_never_happen_change_nothing(seed):
    """With v = 0 there is no visit, so every date is as without the mechanism."""
    old, new = course(seed), course(seed, visits=(0.0, 0.0, 1.0, 1.0))
    for f in FIELDS:
        assert np.array_equal(
            np.asarray(getattr(old, f)), np.asarray(getattr(new, f)), equal_nan=True
        ), f
    assert new.isolation_route != "visit"


@pytest.mark.parametrize("seed", range(20))
def test_a_certain_visit_and_detection_isolates_on_the_first_detectable_day(seed):
    """With v = q = 1 the case is found when its latent period ends, or earlier."""
    old, new = course(seed), course(seed, visits=(1.0, 1.0, 1.0, 1.0))
    expected = min(old.monitor_isolation_period, new.latent_period)
    assert new.monitor_isolation_period == expected
    if new.latent_period < old.monitor_isolation_period:
        assert new.isolation_route == "visit"


@pytest.mark.parametrize("seed", range(20))
def test_detection_needs_a_visit_and_never_comes_before_the_latent_period(seed):
    """A detection falls on a visit day, after the latent period; visits stop at isolation."""
    new = course(seed, visits=(0.3, 0.6, 0.5, 0.5))
    if new.isolation_route == "visit":
        assert new.monitor_isolation_period in new.visit_days
        assert new.monitor_isolation_period >= new.latent_period
    assert all(0 <= d <= new.monitor_isolation_period for d in new.visit_days)


@pytest.mark.parametrize("seed", range(20))
def test_symptomatic_cases_visit_after_onset_at_the_illness_rate(seed):
    """With v_o = 0 and v_s = 1 the visits are every day from onset to isolation."""
    new = course(seed, visits=(0.0, 1.0, 0.0, 0.0), asymptomatic_share=0.0)
    onset = new.incubation_period
    iso = new.monitor_isolation_period
    assert all(d >= onset for d in new.visit_days)
    assert new.visit_days == list(range(int(onset), iso + 1)) or iso < onset


@pytest.mark.parametrize("seed", range(10))
def test_first_visit_after_onset_counts_the_confirming_visit(seed):
    """Without visits the case still sees a doctor when it confirms itself."""
    new = course(seed, visits=(0.0, 0.0, 0.0, 0.0), asymptomatic_share=0.0)
    if new.isolation_route == "symptom":
        assert new.first_visit_after_onset == new.monitor_isolation_period - new.incubation_period


def test_asymptomatic_cases_can_be_found_at_a_visit():
    """An asymptomatic case has no onset, so only a visit (or its end) finds it."""
    found = [course(s, visits=(1.0, 1.0, 1.0, 1.0), asymptomatic_share=1.0) for s in range(10)]
    assert all(c.isolation_route == "visit" for c in found)
    assert all(np.isnan(c.first_visit_after_onset) for c in found)


def test_health_care_contacts_are_met_on_visit_days_and_hospital_days():
    """Each contact is met once, on a visit before isolation or a day from isolation on."""
    rng = np.random.default_rng(1)
    m = assign_health_care_days(50, [2, 5], isolation=7, window_end=10, rng=rng)
    assert m.shape == (50, 11)
    assert (m.sum(axis=1) == 1).all()
    days = set(np.flatnonzero(m.any(axis=0)))
    assert days <= {2, 5, 7, 8, 9, 10}


def test_no_contact_day_means_no_health_care_contact():
    """Only a window ending before isolation (no visit, no hospital day) leaves no day."""
    m = assign_health_care_days(5, [], isolation=4, window_end=3, rng=np.random.default_rng(0))
    assert m.shape == (0, 4)


def test_zero_contacts_gives_an_empty_matrix():
    """No contact, no row."""
    m = assign_health_care_days(0, [1], isolation=3, window_end=6, rng=np.random.default_rng(0))
    assert m.shape == (0, 7)


# --- objective (B103) ---------------------------------------------------------------------

from covsyn.calibration import firefly_optimizer as fo  # noqa: E402
from covsyn.calibration.parameter_space import pad_pre_b54_vector  # noqa: E402


def test_the_first_visit_targets_exist_and_older_vectors_leave_them_unmeasured():
    """Both targets exist; with no first visit they stay unmeasured (NaN, not charged)."""
    assert "onset_to_first_visit_mean" in fo.OUTCOME_TARGETS
    assert "first_visit_within_3_days" in fo.OUTCOME_TARGETS
    assert fo.first_visit_measures([]) == {}
    assert fo.first_visit_measures([None, np.nan]) == {}


def test_first_visit_measures_are_the_mean_and_the_share_within_3_days():
    """Mean 2 and 3 of 4 within 3 days; NaN left out."""
    m = fo.first_visit_measures([0, 1, 3, 4, np.nan])
    assert m["onset_to_first_visit_mean"] == pytest.approx(2.0)
    assert m["first_visit_within_3_days"] == pytest.approx(0.75)


def test_without_visits_the_medical_timing_is_the_true_first_contact_day():
    """Before B103: day 1 is 1 day before onset (early), day 10 is 8 days after (late)."""
    course = {"incubation_period": 2.0}
    contact = {
        "health_care_contacts_matrix": np.array(
            [[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]]
        )
    }
    assert fo.medical_timing_counts(course, contact) == (1.0, 1.0, 2.0)


def test_asymptomatic_cases_have_no_medical_timing():
    """No onset, nothing to time."""
    course = {"incubation_period": np.nan, "hospital_visits_on": True}
    assert fo.medical_timing_counts(course, {}) == (0.0, 0.0, 0.0)


def test_a_208_long_warm_start_is_padded_with_the_visit_seeds():
    """A vector of the runs before B103 gets the seeds of P[208..211]."""
    seed = np.arange(212, dtype=float)
    padded = pad_pre_b54_vector(np.zeros(208), seed)
    assert padded.size == 212
    assert np.array_equal(padded[208:], seed[208:])


def test_with_visits_contacts_after_confirmation_are_not_recorded():
    """Cheng's investigation ends at confirmation, so hospital days after it do not count."""
    from covsyn.calibration.cheng_recording import MATRIX

    contact = {key: np.zeros((0, 12), dtype=bool) for key in MATRIX.values()}
    hc = np.zeros((3, 12), dtype=bool)
    hc[0, 3], hc[1, 5], hc[2, 11] = True, True, True  # onset day 3, confirmed day 6
    contact[MATRIX["health_care"]] = hc
    course = {
        "incubation_period": 3.0,
        "positive_test_date": 6.0,
        "infection_day": 0.0,
        "hospital_visits_on": True,
    }
    early, late, total = fo.medical_timing_counts(course, contact)
    assert total == pytest.approx(2.0)
    assert early == pytest.approx(2.0)
    assert late == 0.0
