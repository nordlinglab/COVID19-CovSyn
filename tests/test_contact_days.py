# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Daily contacts and infections by day from onset, per setting.

The earlier version's supplementary figure of contact day versus infection day per layer.
"""

import numpy as np
import pytest

from covsyn.figures import contact_days as cd

WINDOW = np.arange(-3, 5)


def _course(onset):
    return {"infection_day": 0.0, "incubation_period": onset}


def _contact(layer="household", matrix=None, times=None, **extra):
    key = {
        "household": "household_contacts_matrix",
        "school": "school_class_contacts_matrix",
        "workplace": "workplace_contacts_matrix",
        "health_care": "health_care_contacts_matrix",
        "municipality": "municipality_contacts_matrix",
    }
    record = {k: np.zeros((0, 0), dtype=bool) for k in key.values()}
    record[key[layer]] = np.array(matrix if matrix is not None else np.zeros((0, 0)), dtype=bool)
    record[f"{layer}_effective_contacts_infection_time"] = times or []
    record.update(extra)
    return record


def test_counts_every_contact_day_and_the_infection_day_from_onset():
    """Each day a contact is met counts once; an infection counts on its own day.

    Onset on day 2: contact 0 met on days 1 and 2 and infected on day 2, contact 1 met on
    day 4 and not infected.
    """
    matrix = [[0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0]]
    contacts, infections = cd.daily_counts(
        [_course(2)], [_contact(matrix=matrix, times=[2.0, np.nan])], "household", WINDOW
    )
    assert dict(zip(WINDOW, contacts, strict=True)) == {
        -3: 0,
        -2: 0,
        -1: 1,
        0: 1,
        1: 0,
        2: 1,
        3: 0,
        4: 0,
    }
    assert dict(zip(WINDOW, infections, strict=True)) == {
        -3: 0,
        -2: 0,
        -1: 0,
        0: 1,
        1: 0,
        2: 0,
        3: 0,
        4: 0,
    }


def test_a_fractional_infection_time_counts_on_its_day():
    """Infection times are days from the case's infection; 3.6 is day 3."""
    contacts, infections = cd.daily_counts(
        [_course(2)], [_contact(matrix=[[0, 0, 0, 1]], times=[3.6])], "household", WINDOW
    )
    assert infections[list(WINDOW).index(1)] == 1


def test_cases_without_symptoms_are_left_out():
    """Without an onset there is no day to count from, as in the earlier version."""
    contacts, infections = cd.daily_counts(
        [_course(np.nan)], [_contact(matrix=[[1, 1]], times=[1.0])], "household", WINDOW
    )
    assert contacts.sum() == 0 and infections.sum() == 0


def test_days_outside_the_window_are_left_out():
    """Onset on day 0: day 7 is 7 days after onset, outside a window ending at 4."""
    matrix = [[1, 0, 0, 0, 0, 0, 0, 1]]
    contacts, _ = cd.daily_counts(
        [_course(0)], [_contact(matrix=matrix, times=[np.nan])], "household", WINDOW
    )
    assert contacts.sum() == 1 and contacts[list(WINDOW).index(0)] == 1


def test_a_case_with_no_contacts_adds_nothing():
    """Empty contact records give zero counts."""
    contacts, infections = cd.daily_counts([_course(1)], [_contact()], "household", WINDOW)
    assert contacts.sum() == 0 and infections.sum() == 0


def test_the_population_running_out_leaves_later_rows_uninfected():
    """The synthesis stops recording infection times when the population runs out."""
    matrix = [[0, 1, 0], [0, 1, 0]]
    contacts, infections = cd.daily_counts(
        [_course(1)], [_contact(matrix=matrix, times=[1.0])], "household", WINDOW
    )
    assert contacts[list(WINDOW).index(0)] == 2 and infections.sum() == 1


def test_municipality_events_count_their_expected_contacts_and_infections():
    """Event rows are replaced by the expected counts per day, as the Cheng record does."""
    record = _contact(
        "municipality",
        matrix=[[0, 1, 0], [1, 1, 1]],
        times=[np.nan, 1.0],
        municipality_event_mask=[False, True],
        municipality_event_expected_contacts=[0.0, 2.5, 0.0],
        municipality_event_expected_infections=[0.0, 0.5, 0.0],
    )
    contacts, infections = cd.daily_counts([_course(1)], [record], "municipality", WINDOW)
    day0 = list(WINDOW).index(0)
    assert contacts[day0] == pytest.approx(1 + 2.5) and contacts.sum() == pytest.approx(3.5)
    assert infections[day0] == pytest.approx(0.5) and infections.sum() == pytest.approx(0.5)


def test_an_unknown_layer_is_refused():
    """Only the five settings of the model are counted."""
    with pytest.raises(ValueError, match="layer"):
        cd.daily_counts([_course(1)], [_contact()], "community", WINDOW)


def test_summary_gives_mean_range_and_attack_rate_per_day():
    """Attack rate per run is infections over contacts; a day without contacts is undefined."""
    contacts = np.array([[10.0, 0.0], [30.0, 0.0]])
    infections = np.array([[1.0, 0.0], [3.0, 0.0]])
    rows = cd.summary("household", np.array([0, 1]), contacts, infections)
    assert rows[0]["contacts_mean"] == 20 and rows[0]["attack_rate_mean"] == pytest.approx(10)
    assert np.isnan(rows[1]["attack_rate_mean"])
    assert rows[0]["contacts_lb"] == pytest.approx(10.5) and rows[0]["contacts_ub"] == 29.5


def test_summary_of_no_runs_is_refused():
    """Without runs there is nothing to average."""
    with pytest.raises(ValueError, match="no simulation runs"):
        cd.summary("household", WINDOW, np.zeros((0, len(WINDOW))), np.zeros((0, len(WINDOW))))
