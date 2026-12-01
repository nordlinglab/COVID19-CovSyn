# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B99: a first-wave seed in hospital before its diagnosis meets the ward, not the outside."""

import copy

import numpy as np
import pytest

from covsyn.model.data_synthesize import Draw_contact_data

LAYERS = {
    "household": "household_contacts_matrix",
    "school": "school_class_contacts_matrix",
    "workplace": "workplace_contacts_matrix",
    "health_care": "health_care_contacts_matrix",
    "municipality": "municipality_contacts_matrix",
}


def contacts(rule, days=20, rows=3, seed=0):
    """A contact object with every layer meeting `rows` people on every day."""
    np.random.seed(seed)
    c = object.__new__(Draw_contact_data)
    for attribute in LAYERS.values():
        setattr(c, attribute, np.ones((rows, days), dtype=bool))
    c.municipality_event_mask = None
    c.hospital_rule = rule
    c.apply_hospital_rule()
    return c


def test_outside_contacts_stop_between_admission_and_confirmation():
    """Household, school, work and community lose the days in hospital, keep the others."""
    c = contacts({"admission": 5, "confirmed": 12, "rate": 0.0})
    for layer in ("household", "school", "workplace", "municipality"):
        m = getattr(c, LAYERS[layer])
        assert not m[:, 5:12].any()
        assert m[:, :5].all() and m[:, 12:].all()


def test_ward_contacts_replace_the_health_care_contacts_in_hospital():
    """In hospital the clinic contacts go and Poisson ward contacts come.

    Each ward contact is met on one day only.
    """
    c = contacts({"admission": 5, "confirmed": 12, "rate": 10.0})
    m = c.health_care_contacts_matrix
    original, added = m[:3], m[3:]
    assert not original[:, 5:12].any() and original[:, :5].all()
    assert added.shape[0] > 0
    assert (added.sum(axis=1) == 1).all()
    days = np.nonzero(added)[1]
    assert days.min() >= 5 and days.max() <= 11


def test_the_ward_contact_count_follows_the_rate():
    """The ward contacts average the rate times the days in hospital."""
    n = [
        contacts(
            {"admission": 0, "confirmed": 10, "rate": 10.0}, seed=s
        ).health_care_contacts_matrix.shape[0]
        - 3
        for s in range(40)
    ]
    assert np.mean(n) == pytest.approx(100, rel=0.1)


def test_outside_only_leaves_health_care_untouched():
    """The control without ward contacts: rate None keeps the model's health care."""
    c = contacts({"admission": 5, "confirmed": 12, "rate": None})
    assert c.health_care_contacts_matrix.all()
    assert not c.household_contacts_matrix[:, 5:12].any()


def test_a_contact_left_without_any_day_is_dropped():
    """A contact met only in the hospital window is dropped, its event flag with it."""
    c = object.__new__(Draw_contact_data)
    for attribute in LAYERS.values():
        m = np.zeros((2, 10), dtype=bool)
        m[0, 6] = True  # only inside the hospital window
        m[1, 2] = True
        setattr(c, attribute, m)
    c.municipality_event_mask = np.array([True, False])
    c.hospital_rule = {"admission": 5, "confirmed": 8, "rate": 0.0}
    c.apply_hospital_rule()
    assert c.household_contacts_matrix.shape[0] == 1
    assert c.municipality_event_mask.tolist() == [False]


def test_an_empty_health_care_matrix_gets_ward_contacts():
    """A case with no clinic contacts still gets ward contacts."""
    c = object.__new__(Draw_contact_data)
    for attribute in LAYERS.values():
        setattr(c, attribute, np.ones((1, 15), dtype=bool))
    c.health_care_contacts_matrix = np.zeros((0, 15), dtype=bool)
    c.municipality_event_mask = None
    c.hospital_rule = {"admission": 2, "confirmed": 9, "rate": 50.0}
    np.random.seed(1)
    c.apply_hospital_rule()
    assert c.health_care_contacts_matrix.shape[0] > 0


@pytest.mark.parametrize(
    "bad",
    [{"admission": 9, "confirmed": 9, "rate": 1.0}, {"admission": 3, "confirmed": 9, "rate": -1.0}],
)
def test_an_empty_stay_or_a_negative_rate_is_refused(bad):
    """A stay without a day before confirmation, or a negative rate, is an error."""
    with pytest.raises(ValueError):
        contacts(bad)


def test_the_admission_table_records_cases_34_and_27():
    """The two seeds with a recorded day in hospital before diagnosis."""
    from covsyn.model.data_synthesis_main import load_admissions

    out = load_admissions("variable/taiwan_first_wave_admissions.csv")
    assert out == {34: "2020-02-14", 27: "2020-02-11"}


def test_the_option_needs_the_observed_course(run10_vector, demographic_parameters):
    """Ward contacts need the recorded course (B98)."""
    from covsyn.model.data_synthesis_main import run_covid

    vector = np.concatenate([run10_vector, [1.0, 1.67, 21, 1000, 1.0], [1.74], [10.0, 1.0], [1.0]])
    with pytest.raises(ValueError):
        run_covid(
            0,
            vector,
            copy.deepcopy(demographic_parameters),
            save_file=False,
            mode="taiwan_first_outbreak_feb29",
            hospital_contacts=10.0,
        )


def test_run_covid_gives_cases_34_and_27_ward_contacts(run10_vector, demographic_parameters):
    """Seeds 34 and 27 meet more health care contacts with the ward rule than without.

    Both runs take the observed course with isolation at confirmation.
    """
    from covsyn.model.data_synthesis_main import run_covid

    vector = np.concatenate([run10_vector, [1.0, 1.67, 21, 1000, 1.0], [1.74], [10.0, 1.0], [1.0]])
    kw = dict(
        save_file=False,
        mode="taiwan_first_outbreak_feb29",
        seed_course="observed",
        observed_isolation="confirmed",
    )
    runs = {}
    for name, extra in (("base", {}), ("ward", {"hospital_contacts": 20.0})):
        _, _, courses, contact = run_covid(
            0, vector, copy.deepcopy(demographic_parameters), **kw, **extra
        )
        runs[name] = {
            c.get("seed_case_id"): k
            for c, k in zip(courses, contact, strict=True)
            if c.get("seed_type") is not None
        }
    for case_id in (34, 27):
        base = len(runs["base"][case_id]["health_care_effective_contacts"])
        ward = len(runs["ward"][case_id]["health_care_effective_contacts"])
        assert ward > base
