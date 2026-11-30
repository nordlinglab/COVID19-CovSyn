# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B96: the directed search's rules, fixed before it runs."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from covsyn.calibration import directed_search as ds

TARGETS = {"a": (0.0, 1.0, 1.0), "b": (10.0, 20.0, 1.0), "free": (0.0, 1.0, 0.0)}


def scale(name, lo, hi):
    """The band width, the scale the tests use."""
    return hi - lo


def test_the_blocks_cover_every_parameter_once():
    """Five contact layers of 7, the overdispersion pair, then the course in nines."""
    blocks = ds.parameter_blocks(208)
    assert [b for block in blocks for b in block] == list(range(208))
    assert blocks[:6] == [list(range(i, i + 7)) for i in range(0, 35, 7)] + [[35, 36]]
    assert all(len(b) == 9 for b in blocks[6:-1]) and 1 <= len(blocks[-1]) <= 9
    assert len(blocks) == 6 + 19


def test_the_blocks_refuse_a_vector_shorter_than_the_contact_blocks():
    """A vector without the contact blocks is an error, not a short block list."""
    with pytest.raises(ValueError):
        ds.parameter_blocks(30)


def test_the_screening_score_counts_charged_targets_outside_their_band():
    """Only charged targets count; the miss is in units of the target's scale."""
    measured = {"a": 1.5, "b": 15.0, "free": 9.0}
    assert ds.screening_score(measured, 7.0, TARGETS, scale) == (1, pytest.approx(0.5), 7.0)


def test_a_missing_or_nan_measure_counts_as_outside():
    """A target that could not be measured is a miss of infinite size."""
    score = ds.screening_score({"a": float("nan")}, 1.0, TARGETS, scale)
    assert score[0] == 2 and score[1] == float("inf")


def test_fewer_misses_beat_a_lower_cost():
    """The order is: misses, then their size, then the cost."""
    one_miss = ds.screening_score({"a": 1.1, "b": 15.0}, 1.0, TARGETS, scale)
    none = ds.screening_score({"a": 0.5, "b": 15.0}, 50.0, TARGETS, scale)
    assert none < one_miss


def check(value, target, ok=True):
    """A judged checklist row."""
    return {"name": "x", "value": value, "target": target, "ok": ok}


def test_the_checklist_score_counts_ok_tilde_as_outside():
    """ok~ is outside the target even though the checklist passes it (B96)."""
    checks = [check(5.0, [0, 10]), check(11.0, [0, 10], ok=True), check(-5.0, [0, 10], ok=False)]
    assert ds.checklist_score(checks, 3.0) == (2, pytest.approx(0.1 + 0.5), 3.0)


def test_a_one_sided_target_is_scaled_by_its_finite_end():
    """A miss of 2 below a floor of 4 is 0.5; 2 above a ceiling of 10 is 0.2."""
    checks = [check(2.0, [4.0, None]), check(12.0, [None, 10.0])]
    assert ds.checklist_score(checks, 0.0) == (2, pytest.approx(0.5 + 0.2), 0.0)


def test_informational_checks_and_a_missing_value():
    """Informational rows are skipped; a missing value is an infinite miss."""
    checks = [{"name": "info", "value": 99.0, "target": None, "ok": None}, check(None, [0, 1])]
    score = ds.checklist_score(checks, 0.0)
    assert score[0] == 1 and score[1] == float("inf")


def test_an_empty_checklist_scores_zero():
    """No judged checks, no misses."""
    assert ds.checklist_score([], 4.0) == (0, 0.0, 4.0)


def test_a_crossover_copies_one_block_from_the_donor():
    """Only the block changes, and the input vector is left as it was."""
    base, donor = np.zeros(10), np.arange(10.0)
    moved = ds.crossover(base, [2, 3, 4], donor)
    assert list(moved) == [0, 0, 2, 3, 4, 0, 0, 0, 0, 0]
    assert list(base) == [0.0] * 10  # the input is not changed


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), sigma=st.floats(0.01, 5.0))
def test_a_perturbation_stays_in_bounds_and_inside_its_block(seed, sigma):
    """Clipped to the bounds; fixed parameters and other blocks untouched."""
    rng = np.random.default_rng(seed)
    lower = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    upper = np.array([1.0, 1.0, 1.0, 1.0, 1.0])  # index 2 is fixed
    base = np.full(5, 0.5)
    base[2] = 1.0
    moved = ds.perturb(base, [1, 2, 3], lower, upper, rng, sigma)
    assert np.all(moved >= lower) and np.all(moved <= upper)
    assert moved[0] == 0.5 and moved[4] == 0.5 and moved[2] == 1.0


def test_the_search_accepts_only_a_strictly_better_score():
    """A move to an equal score is refused, so a flat objective never moves."""
    starts = [np.zeros(40), np.ones(40)]
    lower, upper = np.zeros(40), np.ones(40)
    best, score, history = ds.search(
        starts[0],
        lambda P: (0, 0.0, 1.0),
        starts,
        lower,
        upper,
        steps=10,
        rng=np.random.default_rng(1),
    )
    assert np.array_equal(best, starts[0]) and score == (0, 0.0, 1.0)
    assert len(history) == 10 and not any(h["accepted"] for h in history)


def test_the_search_improves_a_simple_objective_and_is_reproducible():
    """It finds the donor's blocks when they score better; the same seed gives the same path."""
    target = np.full(40, 0.8)
    starts = [np.zeros(40), target.copy()]
    lower, upper = np.zeros(40), np.ones(40)

    def evaluate(P):
        return (0, 0.0, float(np.sum((P - target) ** 2)))

    runs = [
        ds.search(
            starts[0], evaluate, starts, lower, upper, steps=60, rng=np.random.default_rng(96)
        )
        for _ in range(2)
    ]
    assert np.array_equal(runs[0][0], runs[1][0])
    assert runs[0][1][2] < evaluate(starts[0])[2]
    assert all(h["accepted"] == (h["score"] < h["previous"]) for h in runs[0][2])


def test_zero_steps_return_the_start():
    """No steps, no evaluation beyond the start."""
    start = np.full(40, 0.3)
    best, score, history = ds.search(
        start,
        lambda P: (1, 1.0, 1.0),
        [start],
        np.zeros(40),
        np.ones(40),
        steps=0,
        rng=np.random.default_rng(0),
    )
    assert np.array_equal(best, start) and score == (1, 1.0, 1.0) and history == []


def test_a_search_needs_a_start():
    """An empty start list is refused."""
    with pytest.raises(ValueError):
        ds.search(
            np.zeros(40),
            lambda P: (0, 0.0, 0.0),
            [],
            np.zeros(40),
            np.ones(40),
            steps=1,
            rng=np.random.default_rng(0),
        )


def test_a_full_size_vector_moves_only_inside_the_bounds():
    """208 parameters, the real block layout."""
    rng = np.random.default_rng(3)
    lower, upper = np.zeros(208), np.ones(208)
    starts = [rng.random(208) for _ in range(12)]
    best, _, history = ds.search(
        starts[0], lambda P: (0, 0.0, float(P.sum())), starts, lower, upper, steps=50, rng=rng
    )
    assert np.all(best >= 0) and np.all(best <= 1) and len(history) == 50


def test_the_rules_are_the_ones_b96_fixed():
    """The constants match the rules written into B96 before the search ran."""
    assert ds.SCREENING_STREAM == 250 and ds.SIMULATIONS == 3000
    assert ds.SEARCHED_STARTS == 3 and ds.STEPS == 120 and ds.SIGMA == 0.1
    assert ds.CROSSOVER_PROBABILITY == 0.5 and ds.RNG_SEED == 96
    assert ds.CHOICE_STREAM == 301 and ds.VALIDATION_STREAMS == (298, 299)
