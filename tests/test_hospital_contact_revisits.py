# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B109: health care contacts met again at later visits (2) or on following days (3).

B103 met each health care contact on one day, and the exposure while infectious and before
isolation fell by 82-98% against the original repeating contacts (paired attribution of
2026-12-09). P[213] = 2 (revisit) lets a contact first met at a visit before isolation be met
again, with P[22] each time, at every later visit before isolation and on the isolation day,
as at a return to the same facility. P[213] = 3 (daily, a diagnostic control) lets every
contact recur on each following day with P[22] until the first day without contact, the
original curve's rule with B103's first days. P[213] = 1 stays B105.
"""

import numpy as np
import pytest

from covsyn.model.data_synthesize import assign_health_care_days, hospital_repeat_mode


@pytest.mark.parametrize(
    ("value", "mode"), [(0.0, None), (1.0, "ward"), (2.0, "revisit"), (3.0, "daily")]
)
def test_the_switch_names_the_repeat_rule(value, mode):
    """P[213] 0-3 give no repeats, B105, revisits and daily repeats."""
    p = np.zeros(214)
    p[213] = value
    assert hospital_repeat_mode(p) == mode


def test_a_shorter_vector_has_no_repeats():
    """A vector that ends before P[213] keeps one-day contacts."""
    assert hospital_repeat_mode(np.ones(213)) is None


@pytest.mark.parametrize("bad", [0.5, 4.0, -1.0, np.nan])
def test_other_switch_values_are_refused(bad):
    """Only 0, 1, 2 and 3 are accepted."""
    p = np.zeros(214)
    p[213] = bad
    with pytest.raises(ValueError):
        hospital_repeat_mode(p)


def _draw(mode, p=0.9, n=2000, visits=(1, 3), iso=5, end=19, seed=7, repeat_seed=11):
    return assign_health_care_days(
        n,
        list(visits),
        iso,
        end,
        np.random.default_rng(seed),
        repeat_p=p,
        repeat_rng=np.random.default_rng(repeat_seed),
        repeat_mode=mode,
    )


@pytest.mark.parametrize("mode", ["revisit", "daily"])
def test_first_days_are_unchanged(mode):
    """Every contact's first day is that of the one-day rule."""
    base = assign_health_care_days(2000, [1, 3], 5, 19, np.random.default_rng(7))
    assert np.array_equal(np.argmax(base, axis=1), np.argmax(_draw(mode), axis=1))


def test_revisits_fall_only_on_later_visits_and_the_isolation_day():
    """A visit contact recurs only on later visit days and the isolation day; others stay single."""
    m = _draw("revisit")
    first = np.argmax(m, axis=1)
    seen_again = 0
    for row, d in zip(m, first, strict=True):
        days = np.flatnonzero(row).tolist()
        if d < 5:
            assert set(days) <= {d} | ({3, 5} if d == 1 else {5})
            seen_again += len(days) > 1
        else:
            assert days == [d]
    assert seen_again > 0


def test_each_revisit_happens_with_p22():
    """A day-1 contact is met on day 3 with probability P[22], independently of day 5."""
    m = _draw("revisit", p=0.4, n=200_000, visits=(1, 3))
    day1 = np.argmax(m, axis=1) == 1
    assert m[day1, 3].mean() == pytest.approx(0.4, abs=0.01)
    assert m[day1, 5].mean() == pytest.approx(0.4, abs=0.01)
    both = (m[day1, 3] & m[day1, 5]).mean()
    assert both == pytest.approx(0.16, abs=0.01)


def test_daily_repeats_run_consecutively_for_every_contact():
    """Under the daily rule visit and hospital contacts alike recur on consecutive days."""
    m = _draw("daily")
    first = np.argmax(m, axis=1)
    longer_visit = 0
    for row, d in zip(m, first, strict=True):
        days = np.flatnonzero(row)
        assert days.tolist() == list(range(d, d + len(days)))
        assert days[-1] <= 19
        longer_visit += d < 5 and len(days) > 1
    assert longer_visit > 0


@pytest.mark.parametrize("mode", ["revisit", "daily"])
def test_p22_zero_gives_one_day_contacts(mode):
    """P[22] = 0 leaves every contact on its first day only."""
    assert (_draw(mode, p=0.0).sum(axis=1) == 1).all()


@pytest.mark.parametrize("mode", ["revisit", "daily"])
def test_empty_inputs_give_empty_matrices(mode):
    """No contact gives an empty matrix."""
    assert _draw(mode, n=0).shape == (0, 20)


def test_an_unknown_mode_is_refused():
    """A repeat mode that is not ward, revisit or daily is refused."""
    with pytest.raises(ValueError):
        _draw("weekly")


@pytest.mark.parametrize("value", [2.0, 3.0])
def test_switched_on_repeats_keep_first_days_and_other_layers(value, demographic_parameters):
    """Under P[213] = 2 or 3 the course, the other layers and every first day stay as with 0."""
    from tests.test_hospital_ward_repeats import _index_case, _vector

    longer = 0
    for seed in range(40):
        ca, a = _index_case(_vector([1.0, 0.0]), seed, demographic_parameters)
        cb, b = _index_case(_vector([1.0, value]), seed, demographic_parameters)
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
