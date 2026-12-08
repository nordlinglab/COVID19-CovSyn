# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B105: health care contacts met in hospital are met again on the following days.

Under the original model each health care contact recurs with P[22] on the day after a contact
(5.55 days per contact, Task 10 r1); B103 met each one on a single day, cutting the exposure
before isolation by about 70% (check of 2026-12-08). B105 restores the repeats for the contacts
first met in hospital (from the isolation day): each following day with probability P[22], until
the first day without contact. An outpatient visit's contacts stay one-day contacts. The repeats
use their own stream. P[213] = 1 turns B105 on; shorter vectors keep B104.
"""

import numpy as np
import pytest

from covsyn.model.data_synthesize import (
    HOSPITAL_WARD_REPEAT_INDEX,
    assign_health_care_days,
    hospital_ward_repeats_on,
)


def test_the_switch_is_read_only_from_vectors_that_reach_p213():
    """A 213-long vector (B104) has no switch; a 214-long one reads it."""
    assert HOSPITAL_WARD_REPEAT_INDEX == 213
    assert hospital_ward_repeats_on(np.ones(213)) is False
    p = np.ones(214)
    assert hospital_ward_repeats_on(p) is True
    p[213] = 0.0
    assert hospital_ward_repeats_on(p) is False


@pytest.mark.parametrize("bad", [0.5, 2.0, -1.0, np.nan])
def test_a_switch_other_than_zero_or_one_is_refused(bad):
    """Only 0 and 1 are accepted."""
    p = np.ones(214)
    p[213] = bad
    with pytest.raises(ValueError):
        hospital_ward_repeats_on(p)


def _draw(repeat_p, repeat_rng, n=40, visits=(1, 3), iso=5, end=19, seed=7):
    return assign_health_care_days(
        n,
        list(visits),
        iso,
        end,
        np.random.default_rng(seed),
        repeat_p=repeat_p,
        repeat_rng=repeat_rng,
    )


def test_without_repeats_the_draws_are_those_of_b104():
    """No repeat_p reproduces B104's draws exactly."""
    a = assign_health_care_days(40, [1, 3], 5, 19, np.random.default_rng(7))
    assert np.array_equal(a, _draw(None, None))


def test_first_days_are_unchanged_by_the_repeats():
    """The first contact day of every contact is the same with and without repeats."""
    a = _draw(None, None)
    b = _draw(0.9, np.random.default_rng(11))
    assert np.array_equal(np.argmax(a, axis=1), np.argmax(b, axis=1))


def test_outpatient_contacts_stay_single_days_and_ward_contacts_run_consecutively():
    """Visit contacts last one day; hospital contacts run on consecutive days in the window."""
    m = _draw(0.9, np.random.default_rng(11), n=2000)
    first = np.argmax(m, axis=1)
    for row, d in zip(m, first, strict=True):
        days = np.flatnonzero(row)
        if d < 5:
            assert days.tolist() == [d]
        else:
            assert days.tolist() == list(range(d, d + len(days)))
            assert days[-1] <= 19


def test_the_run_length_is_geometric_in_p22():
    """A hospital contact lasts 1 + Geometric days, mean 1/(1-p), when the window allows.

    The contacts are first met on or after the isolation day (0 here).
    """
    n, p = 100_000, 0.6
    m = assign_health_care_days(
        n, [], 0, 400, np.random.default_rng(1), repeat_p=p, repeat_rng=np.random.default_rng(2)
    )
    first = np.argmax(m, axis=1)
    early = first < 300
    assert m[early].sum(axis=1).mean() == pytest.approx(1 / (1 - p), rel=0.02)


def test_p22_zero_or_one():
    """P[22] = 0 gives no repeat; P[22] = 1 keeps a hospital contact to the window end."""
    m0 = _draw(0.0, np.random.default_rng(3))
    assert (m0.sum(axis=1) == 1).all()
    m1 = _draw(1.0, np.random.default_rng(3), n=200)
    first = np.argmax(m1, axis=1)
    ward = first >= 5
    assert (m1[ward].sum(axis=1) == 19 - first[ward] + 1).all()


def test_repeats_need_their_own_stream():
    """Repeats without their own generator are refused."""
    with pytest.raises(ValueError):
        _draw(0.5, None)


def test_empty_inputs_give_empty_matrices_with_repeats():
    """No contact gives an empty matrix with repeats on."""
    rng = np.random.default_rng(0)
    assert assign_health_care_days(
        0, [1], 3, 6, rng, repeat_p=0.5, repeat_rng=np.random.default_rng(1)
    ).shape == (0, 7)


def _vector(extra):
    """A B103 vector (the middle of the v2 search box) with the given P[212..] appended."""
    from tests.conftest import REPO_ROOT

    box = np.load(REPO_ROOT / "variable" / "initial_population_v2.npz")
    middle = (box["lower"] + box["upper"]) / 2
    middle[208:212] = (0.1, 0.5, 0.2, 0.3)
    return np.concatenate([middle, extra])


def _index_case(P, seed, demographic_parameters):
    import copy

    from covsyn.model.data_synthesis_main import run_covid

    _, _, courses, contacts = run_covid(
        seed, P, copy.deepcopy(demographic_parameters), save_file=False
    )
    return courses[0], contacts[0]


@pytest.mark.parametrize("seed", [3, 17])
def test_a_switched_off_p213_runs_exactly_as_b104(seed, demographic_parameters):
    """P[213] = 0 leaves every output of the index case as under the 213-long vector."""
    _, a = _index_case(_vector([1.0]), seed, demographic_parameters)
    _, b = _index_case(_vector([1.0, 0.0]), seed, demographic_parameters)
    for key in (
        "health_care_contacts_matrix",
        "household_contacts_matrix",
        "municipality_contacts_matrix",
    ):
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]))


def test_switched_on_ward_contacts_recur_and_nothing_else_moves(demographic_parameters):
    """Under P[213] = 1 the hospital contacts span several days.

    Their first days, the course and the other layers stay as with the switch off.
    """
    longer = 0
    for seed in range(40):
        ca, a = _index_case(_vector([1.0, 0.0]), seed, demographic_parameters)
        cb, b = _index_case(_vector([1.0, 1.0]), seed, demographic_parameters)
        assert ca["monitor_isolation_period"] == cb["monitor_isolation_period"]
        assert np.array_equal(
            np.asarray(a["household_contacts_matrix"]), np.asarray(b["household_contacts_matrix"])
        )
        ma = np.asarray(a["health_care_contacts_matrix"], dtype=bool)
        mb = np.asarray(b["health_care_contacts_matrix"], dtype=bool)
        assert ma.shape == mb.shape
        if ma.size:
            assert np.array_equal(np.argmax(ma, axis=1), np.argmax(mb, axis=1))
            assert (mb | ~ma).all()
            longer += int((mb.sum(axis=1) > 1).sum())
    assert longer > 0
