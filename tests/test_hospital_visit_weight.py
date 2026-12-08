# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B104: health care contacts favour the visit days by a fixed weight P[212].

Under B103 each health care contact fell on a day drawn with equal weight from the visits before
isolation, the isolation day and the hospital days after it; with about 2.5 visits against some
15 hospital days, the contacts before isolation almost halved (diagnosis of 2026-12-08). P[212]
is the weight of a visit day (and of the isolation day) relative to a hospital day after
isolation. It is fixed, not calibrated; vectors that end before P[212] keep B103's equal weights.
"""

import numpy as np
import pytest

from covsyn.model.data_synthesize import (
    HOSPITAL_VISIT_WEIGHT_INDEX,
    assign_health_care_days,
    hospital_visit_day_weight,
)


def test_the_weight_is_read_only_from_vectors_that_reach_p212():
    """A 212-long vector (the B103 runs) has no weight; a 213-long one has it."""
    assert HOSPITAL_VISIT_WEIGHT_INDEX == 212
    assert hospital_visit_day_weight(np.zeros(212)) is None
    p = np.zeros(213)
    p[212] = 5.0
    assert hospital_visit_day_weight(p) == 5.0


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_a_weight_that_is_not_finite_and_positive_is_refused(bad):
    """Zero, negative and non-finite weights are refused."""
    p = np.ones(213)
    p[212] = bad
    with pytest.raises(ValueError):
        hospital_visit_day_weight(p)


def test_without_a_weight_the_draws_are_those_of_b103():
    """visit_weight=None reproduces B103's draws exactly."""
    a = assign_health_care_days(40, [1, 3], 5, 12, np.random.default_rng(7))
    b = assign_health_care_days(40, [1, 3], 5, 12, np.random.default_rng(7), visit_weight=None)
    assert np.array_equal(a, b)


def test_the_weight_moves_contacts_to_the_visit_days():
    """With weight w, a visit day is w times as likely as a hospital day after isolation."""
    visits, iso, end = [1, 3], 5, 19  # 2 visits, isolation day, 14 hospital days
    n = 200_000
    for w in (1.0, 5.0, 10.0):
        m = assign_health_care_days(n, visits, iso, end, np.random.default_rng(1), visit_weight=w)
        day = np.argmax(m, axis=1)
        share = np.mean(day <= iso)
        expected = 3 * w / (3 * w + 14)
        assert share == pytest.approx(expected, abs=0.005)
        assert (m.sum(axis=1) == 1).all()


def test_weights_keep_the_random_stream_paired():
    """Weights 1, 5 and 10 consume the same draws, so a paired comparison changes only the days."""
    states = []
    for w in (1.0, 5.0, 10.0):
        rng = np.random.default_rng(3)
        assign_health_care_days(30, [0, 2], 4, 10, rng, visit_weight=w)
        states.append(rng.random())
    assert states[0] == states[1] == states[2]


def test_no_day_and_no_contact_give_empty_matrices_with_a_weight():
    """The empty cases behave as without a weight."""
    rng = np.random.default_rng(0)
    assert assign_health_care_days(5, [], 4, 3, rng, visit_weight=5.0).shape == (0, 4)
    assert assign_health_care_days(0, [1], 3, 6, rng, visit_weight=5.0).shape == (0, 7)
