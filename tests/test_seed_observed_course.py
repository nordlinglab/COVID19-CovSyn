# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""First-wave local seeds of unknown source keep the course recorded in the data (B98)."""

import copy
import inspect

import numpy as np
import pandas as pd
import pytest

from covsyn.data_processing import build_first_wave_seeds as bfs
from covsyn.model.data_synthesize import Draw_course_of_disease_data

FEB7 = "variable/taiwan_first_wave_seeds_feb7.csv"


@pytest.fixture(scope="module")
def cases():
    """The Taiwan case data."""
    return pd.read_excel(bfs.CASES, sheet_name="Individual Data")


def course(observed, seed=1):
    """A course drawn under a fixed seed with the vector-independent default inputs."""
    import random

    np.random.seed(seed)
    random.seed(seed)
    g = {
        "latent_period_shape": 4.0,
        "latent_period_scale": 1.0,
    }
    data = Draw_course_of_disease_data(
        10,
        g,
        {"infectious_period_shape": 4.0, "infectious_period_scale": 1.5},
        {"incubation_period_shape": 4.0, "incubation_period_scale": 1.3},
        {
            "symptom_to_confirmed_shape": 2.0,
            "symptom_to_confirmed_scale": 2.0,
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
        [0.2, 0.9, 0.8],
        age=65,
        observed_course=observed,
    )
    data.draw_course_of_disease()
    return data


CASE24 = {"onset": 6, "confirmed": 34, "icu": 25, "death": None, "recovery": 45}


def test_the_recorded_dates_are_kept():
    """Onset, confirmation, ICU and closure come from the data, counted from infection."""
    c = course({**CASE24, "isolation": "confirmed"})
    assert c.incubation_period == 6
    assert c.positive_test_date == 10 + 34
    assert c.date_of_critically_ill == 10 + 25
    assert c.date_of_recovery == 10 + 45
    assert np.isnan(c.date_of_death)


def test_latency_and_the_pre_onset_window_share_the_onset():
    """The latent period is the onset minus a drawn pre-onset window.

    No second draw of the incubation can then contradict the recorded onset.
    """
    for seed in range(30):
        c = course({**CASE24, "isolation": "confirmed"}, seed)
        assert c.latent_period + c.pre_onset_window == pytest.approx(6)
        assert 0 <= c.pre_onset_window <= min(6, c.infectious_period)
        assert c.latent_period >= 0


@pytest.mark.parametrize("rule, day", [("confirmed", 34), ("icu", 25)])
def test_isolation_starts_at_confirmation_or_at_the_earlier_icu(rule, day):
    """Two assumptions for when contacts drop: the confirmation, or ICU when earlier (B52)."""
    c = course({**CASE24, "isolation": rule})
    assert c.monitor_isolation_period == day


def test_a_recorded_death_is_kept_and_no_recovery_is_drawn():
    """A recorded death is kept."""
    c = course(
        {"onset": 6, "confirmed": 13, "icu": 13, "death": 25, "recovery": None, "isolation": "icu"}
    )
    assert c.date_of_death == 10 + 25
    assert np.isnan(c.date_of_recovery)


def test_an_icu_case_without_an_outcome_closes_after_icu_and_confirmation():
    """With no recorded outcome, closure is drawn after ICU and confirmation."""
    for seed in range(20):
        c = course(
            {
                "onset": 6,
                "confirmed": 35,
                "icu": 34,
                "death": None,
                "recovery": None,
                "isolation": "icu",
            },
            seed,
        )
        assert np.isnan(c.date_of_death)
        assert c.date_of_recovery >= 10 + 35


def test_a_case_without_icu_or_outcome_draws_only_its_closure():
    """Without ICU or outcome, only the closure is drawn."""
    c = course(
        {
            "onset": 6,
            "confirmed": 12,
            "icu": None,
            "death": None,
            "recovery": None,
            "isolation": "icu",
        }
    )
    assert np.isnan(c.date_of_critically_ill)
    assert c.date_of_recovery >= 10 + 12


def test_a_missing_onset_is_drawn_no_later_than_confirmation():
    """Case 50 has symptoms but no onset date: the onset is drawn, capped at confirmation."""
    for seed in range(30):
        c = course(
            {
                "onset": None,
                "confirmed": 3,
                "icu": 3,
                "death": None,
                "recovery": 16,
                "isolation": "icu",
            },
            seed,
        )
        assert np.isfinite(c.incubation_period)
        assert c.incubation_period <= 3


@pytest.mark.parametrize(
    "bad",
    [
        {**CASE24, "isolation": "never"},
        {**CASE24, "onset": 40, "isolation": "icu"},
        {**CASE24, "confirmed": None, "isolation": "icu"},
    ],
)
def test_invalid_observed_courses_are_refused(bad):
    """An unknown isolation rule, an onset after confirmation or no confirmation is an error."""
    with pytest.raises(ValueError):
        course(bad)


def test_the_recorded_course_of_case_24_is_read_from_the_data(cases):
    """Days are counted from the seed's own infection date in the seed table."""
    out = bfs.observed_course(cases, 24, "2020-01-16")
    assert out == {"onset": 6, "confirmed": 34, "icu": 25, "death": None, "recovery": 45}


def test_a_missing_onset_is_none(cases):
    """A missing onset date reads as None."""
    out = bfs.observed_course(cases, 50, "2020-02-24")
    assert out["onset"] is None and out["confirmed"] == 18 and out["icu"] == 18


def test_an_unknown_case_is_refused(cases):
    """A case not in the data is an error."""
    with pytest.raises(KeyError):
        bfs.observed_course(cases, 99999, "2020-01-16")


def test_the_option_defaults_to_the_model_course():
    """The model course stays the default."""
    from covsyn.model.data_synthesis_main import SEED_COURSE_OPTIONS, run_covid

    params = inspect.signature(run_covid).parameters
    assert params["seed_course"].default == "model"
    assert params["observed_isolation"].default == "icu"
    assert set(SEED_COURSE_OPTIONS) == {"model", "observed"}


def test_run_covid_gives_only_recorded_unknown_seeds_their_course(
    tmp_path, cases, run10_vector, demographic_parameters
):
    """In feb7, cases 19, 24 and 27 keep their recorded confirmation.

    A copied seed (negative id) and an imported seed keep the model's course.
    """
    from covsyn.model.data_synthesis_main import run_covid

    path = bfs.write_copied_seeds("feb7", 3, cases, directory=tmp_path)
    table = pd.read_csv(path)
    vector = np.concatenate([run10_vector, [1.0, 1.67, 21, 1000, 1.0], [1.74], [10.0, 1.0], [1.0]])
    _, _, courses, _ = run_covid(
        0,
        vector,
        copy.deepcopy(demographic_parameters),
        save_file=False,
        mode="taiwan_first_outbreak_feb7",
        seed_file=str(path),
        seed_course="observed",
        observed_isolation="confirmed",
    )
    seeds = {c["seed_case_id"]: c for c in courses if c.get("seed_type") is not None}
    for case_id in (19, 24, 27):
        row = table[table.case_id == case_id].iloc[0]
        want = bfs.observed_course(cases, case_id, row.infection_date)
        got = seeds[case_id]
        assert got["positive_test_date"] - got["infection_day"] == want["confirmed"]
        assert got["incubation_period"] == want["onset"]
    copied = [c for k, c in seeds.items() if k < 0]
    assert copied and all(c.get("isolation_route") != "observed" for c in copied)
    imported = [c for c in seeds.values() if c["seed_type"] == "imported"]
    assert all(c.get("isolation_route") != "observed" for c in imported)


def test_the_model_course_is_unchanged_by_default(
    tmp_path, cases, run10_vector, demographic_parameters
):
    """Without the option every course is drawn as before (same seed, same output)."""
    from covsyn.model.data_synthesis_main import run_covid

    vector = np.concatenate([run10_vector, [1.0, 1.67, 21, 1000, 1.0], [1.74], [10.0, 1.0], [1.0]])
    runs = [
        run_covid(
            0,
            vector,
            copy.deepcopy(demographic_parameters),
            save_file=False,
            mode="taiwan_first_outbreak_feb7",
            **kw,
        )[2]
        for kw in ({}, {"seed_course": "model"})
    ]
    key = ["infection_day", "positive_test_date", "monitor_isolation_period"]
    assert [[c[k] for k in key] for c in runs[0]] == [[c[k] for k in key] for c in runs[1]]


# ---------------------------------------------------------------- B100: severe infectious period


def post_onset(c):
    """Infectious days after onset: latent + infectious period - incubation."""
    return c.latent_period + c.infectious_period - c.incubation_period


def test_a_severe_seed_stays_infectious_about_eight_days_after_onset():
    """Hospitalised patients shed infectious virus a median 8 days after onset.

    van Kampen et al. 2021 (IQR 5-11); the drawn post-onset days follow that distribution.
    """
    days = [
        post_onset(course({**CASE24, "isolation": "confirmed", "severe": True}, s))
        for s in range(400)
    ]
    assert np.median(days) == pytest.approx(7.75, abs=1.0)
    assert np.percentile(days, 25) == pytest.approx(5.2, abs=1.0)
    assert np.percentile(days, 75) == pytest.approx(11.1, abs=1.5)
    assert min(days) >= 1


def test_a_severe_seed_keeps_its_recorded_onset_and_dates():
    """The longer period changes no recorded date."""
    c = course({**CASE24, "isolation": "confirmed", "severe": True})
    assert c.incubation_period == 6
    assert c.positive_test_date == 10 + 34
    assert c.date_of_critically_ill == 10 + 25


def test_without_the_flag_the_post_onset_days_stay_the_model_s():
    """The model's own infectious period is shorter; the flag alone lengthens it."""
    plain = [post_onset(course({**CASE24, "isolation": "confirmed"}, s)) for s in range(200)]
    severe = [
        post_onset(course({**CASE24, "isolation": "confirmed", "severe": True}, s))
        for s in range(200)
    ]
    assert np.median(severe) > np.median(plain)


def test_severe_infectious_needs_the_observed_course(run10_vector, demographic_parameters):
    """The longer period is for recorded ICU seeds, so it needs the recorded course."""
    from covsyn.model.data_synthesis_main import run_covid

    vector = np.concatenate([run10_vector, [1.0, 1.67, 21, 1000, 1.0], [1.74], [10.0, 1.0], [1.0]])
    with pytest.raises(ValueError):
        run_covid(
            0,
            vector,
            copy.deepcopy(demographic_parameters),
            save_file=False,
            mode="taiwan_first_outbreak_feb29",
            severe_infectious=True,
        )


def test_only_seeds_with_a_recorded_icu_are_marked_severe():
    """In mar18, the six February seeds went to ICU; the five March seeds did not."""
    from covsyn.model.data_synthesis_main import observed_seed_courses

    courses = observed_seed_courses(
        "variable/taiwan_first_wave_seeds_mar18.csv", "confirmed", severe=True
    )
    severe = sorted(k for k, v in courses.items() if v["severe"])
    assert severe == [19, 24, 27, 34, 50, 268]
    assert not courses[124]["severe"]
