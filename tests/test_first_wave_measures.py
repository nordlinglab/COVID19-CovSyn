# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B106: first-wave transmission follows the population measures of early 2020.

Professor, 2026-12-07: the probability of infecting another person reflects the government's
restrictions and people's awareness. Ng et al. (2021, JAMA Intern Med,
https://doi.org/10.1001/jamainternmed.2021.1644) estimate that population-based measures cut
the reproduction number by 48% (2.50 to 1.30), and their influenza surveillance places the fall
between 2020-01-21 and a month later. A contact on a date before 2020-01-21 takes the early
factor, after 2020-02-21 the late factor, linearly in between; only days up to isolation are
scaled. First-wave modes only; off by default.
"""

from datetime import date

import numpy as np
import pytest

from covsyn.model.measures import (
    MEASURES_FULL,
    MEASURES_START,
    MeasuresTimeline,
)


def test_the_dates_are_those_of_ng_2021():
    """The fall runs from the first case to a month later."""
    assert MEASURES_START == date(2020, 1, 21)
    assert MEASURES_FULL == date(2020, 2, 21)


def test_factors_before_during_and_after_the_fall():
    """Early factor before 01-21, late from 02-21, linear between (31 days)."""
    t = MeasuresTimeline(date(2020, 1, 1), early=2.0, late=1.0)
    f = t.factors(0, 60)  # 2020-01-01 .. 2020-02-29
    assert f[19] == 2.0  # 01-20
    assert f[20] == 2.0  # 01-21, start of the fall
    assert f[20 + 31] == 1.0  # 02-21
    assert f[59] == 1.0
    assert f[20 + 15] == pytest.approx(2.0 - 15 / 31)
    assert np.all(np.diff(f) <= 0)


def test_factors_follow_the_case_infection_day():
    """first_day shifts the dates: the same calendar date gives the same factor."""
    t = MeasuresTimeline(date(2020, 1, 1), early=1.92, late=1.0)
    assert np.array_equal(t.factors(10, 30)[5:], t.factors(15, 25))


def test_a_late_factor_below_one_is_allowed():
    """The normalised variant sets late < 1."""
    f = MeasuresTimeline(date(2020, 3, 1), early=1.5, late=0.8).factors(0, 5)
    assert np.allclose(f, 0.8)


@pytest.mark.parametrize(
    "early,late", [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (np.nan, 1.0), (1.0, np.inf)]
)
def test_bad_factors_are_refused(early, late):
    """Factors must be finite and positive."""
    with pytest.raises(ValueError):
        MeasuresTimeline(date(2020, 1, 1), early=early, late=late)


def test_empty_window():
    """No day gives an empty array."""
    assert MeasuresTimeline(date(2020, 1, 1), 2.0, 1.0).factors(3, 0).shape == (0,)


def _first_wave(seed, demographic_parameters, **kw):
    import copy

    from covsyn.model.data_synthesis_main import run_covid
    from tests.conftest import REPO_ROOT

    box = np.load(REPO_ROOT / "variable" / "initial_population_v2.npz")
    P = (box["lower"] + box["upper"]) / 2
    return run_covid(
        seed,
        P[:208],
        copy.deepcopy(demographic_parameters),
        mode="taiwan_first_outbreak_feb7",
        save_file=False,
        **kw,
    )


def test_off_by_default_and_identity_with_unit_factors(demographic_parameters):
    """measures_early=None is the model as before; early = late = 1 changes nothing either."""
    a = _first_wave(5, demographic_parameters)
    b = _first_wave(5, demographic_parameters, measures_early=1.0, measures_late=1.0)
    assert len(a[2]) == len(b[2])
    for x, y in zip(a[3], b[3], strict=True):
        assert np.array_equal(
            np.asarray(x["household_contacts_matrix"]), np.asarray(y["household_contacts_matrix"])
        )


def test_a_high_early_factor_raises_the_feb7_cases(demographic_parameters):
    """An early factor of 3 gives more cases over 30 runs of the feb7 scenario than none."""
    base = sum(len(_first_wave(s, demographic_parameters)[2]) for s in range(30))
    high = sum(
        len(_first_wave(s, demographic_parameters, measures_early=3.0)[2]) for s in range(30)
    )
    assert high > base


def test_measures_need_a_first_wave_mode(demographic_parameters):
    """Outside the first-wave modes the option is refused."""
    import copy

    from covsyn.model.data_synthesis_main import run_covid

    box = np.load(
        __import__("tests.conftest", fromlist=["REPO_ROOT"]).REPO_ROOT
        / "variable"
        / "initial_population_v2.npz"
    )
    P = (box["lower"] + box["upper"]) / 2
    with pytest.raises(ValueError):
        run_covid(
            1, P[:208], copy.deepcopy(demographic_parameters), save_file=False, measures_early=1.92
        )


def test_post_isolation_protection_zero_removes_post_isolation_health_care_infections(
    demographic_parameters,
):
    """post_isolation_protection=0 leaves no health care infection after the isolation day."""
    for s in range(20):
        _, _, courses, contacts = _first_wave(
            s, demographic_parameters, post_isolation_protection=0.0
        )
        for c, k in zip(courses, contacts, strict=True):
            times = k.get("health_care_effective_contacts_infection_time") or []
            eff = k.get("health_care_effective_contacts") or []
            for e, t in zip(eff, times, strict=False):
                if e == 1:
                    assert t <= c["monitor_isolation_period"]


def test_the_clipped_count_is_saved_only_under_measures(demographic_parameters):
    """measures_clipped is in the contact output only when the factor is on."""
    off = _first_wave(2, demographic_parameters)[3]
    on = _first_wave(2, demographic_parameters, measures_early=1.92)[3]
    assert all("measures_clipped" not in k for k in off)
    assert all(isinstance(k["measures_clipped"], int) for k in on)


def test_the_first_wave_main_scenario_bundles_b98_and_b106():
    """The thesis first-wave main scenario bundles B98 and B106; run_covid's defaults stay.

    Recorded course, isolation at confirmation, measures 1.92 and the imported factor
    calibrated under them.
    """
    import inspect

    from covsyn.model.data_synthesis_main import FIRST_WAVE_MAIN, run_covid

    assert FIRST_WAVE_MAIN == {
        "seed_course": "observed",
        "observed_isolation": "confirmed",
        "measures_early": 1.92,
        "imported_factor": 0.0796,
    }
    defaults = inspect.signature(run_covid).parameters
    assert defaults["seed_course"].default == "model"
    assert defaults["measures_early"].default is None


def test_the_cli_flag_applies_the_main_scenario():
    """--first_wave_main sets the four options; without it they keep their defaults."""
    from covsyn.model.data_synthesis_main import FIRST_WAVE_MAIN, first_wave_options

    base = {
        "seed_course": "model",
        "observed_isolation": "icu",
        "measures_early": None,
        "imported_factor": 0.107,
        "seed_file": None,
    }
    assert first_wave_options(dict(base), False) == base
    applied = first_wave_options(dict(base), True)
    assert {k: applied[k] for k in FIRST_WAVE_MAIN} == FIRST_WAVE_MAIN
    assert applied["seed_file"] is None
