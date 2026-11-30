# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B97: the small re-search's rules, fixed before it runs."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from covsyn.calibration import directed_search_b97 as b97

TARGETS = {"a": (0.0, 1.0, 1.0), "b": (10.0, 20.0, 1.0), "free": (0.0, 1.0, 0.0)}
DIM = 208


def scale(name, lo, hi):
    """The band width, the scale the tests use."""
    return hi - lo


def bounds():
    """Bounds."""
    lower, upper = np.zeros(DIM), np.full(DIM, 10.0)
    lower[39] = upper[39] = 4.0  # a fixed parameter, as P[39] is
    return lower, upper


def vector():
    """Vector."""
    P = np.full(DIM, 2.0)
    P[39] = 4.0
    return P


# ------------------------------------------------------------------ screening key


def test_the_screening_key_takes_each_maximum_on_its_own():
    """Misses and sizes are maximised independently across the two streams (B97)."""
    s250 = ({"a": 1.5, "b": 15.0}, 4.0)  # 1 miss, size 0.5
    s251 = ({"a": 0.5, "b": 5.0}, 6.0)  # 1 miss, size 0.5
    s251b = ({"a": 3.0, "b": 25.0}, 6.0)  # 2 misses, size 2.0 + 0.5
    assert b97.screening_key([s250, s251], TARGETS, scale) == (1, 2, 0.5, 1.0, 5.0)
    key = b97.screening_key([s250, s251b], TARGETS, scale)
    assert key == (2, 3, pytest.approx(2.5), pytest.approx(3.0), 5.0)


def test_a_nan_screening_measure_is_a_miss_of_size_one():
    """B97: a measure that could not be computed counts as a miss of normalised size 1."""
    key = b97.screening_key([({"a": float("nan"), "b": 15.0}, 1.0)] * 2, TARGETS, scale)
    assert key[:4] == (1, 2, 1.0, 2.0)


def test_uncharged_targets_do_not_count():
    """Uncharged targets do not count."""
    key = b97.screening_key([({"a": 0.5, "b": 15.0, "free": 99.0}, 1.0)] * 2, TARGETS, scale)
    assert key[:4] == (0, 0, 0.0, 0.0)


def test_the_screening_key_needs_the_two_streams():
    """The screening key needs the two streams."""
    with pytest.raises(ValueError):
        b97.screening_key([], TARGETS, scale)


# ------------------------------------------------------------------ checklist key


def row(name, value, target, ok=True):
    """Row."""
    return {"name": name, "value": value, "target": target, "ok": ok}


def test_the_checklist_key_skips_the_eight_input_checks():
    """The 8 items that depend only on the stream are not judged (B97)."""
    checks = [row(name, 999.0, [0.0, 1.0]) for name in b97.INPUT_CHECKS]
    checks.append(row("judged", 0.5, [0.0, 1.0]))
    assert b97.checklist_key([checks, checks], 2.0) == (0, 0, 0.0, 0.0, 2.0)
    assert len(b97.INPUT_CHECKS) == 8


def test_the_checklist_key_counts_strict_misses_including_ok_tilde():
    """ok~ (ok but value outside) is a miss; the end of the band is inside."""
    checks = [row("edge", 1.0, [0.0, 1.0]), row("tilde", 1.5, [0.0, 1.0], ok=True)]
    assert b97.checklist_key([checks, checks], 0.0)[:4] == (1, 2, 0.5, 1.0)


def test_the_checklist_key_divides_a_one_sided_miss_by_its_finite_end_or_one():
    """A one-sided target uses |finite end|, and 1 when that end is 0."""
    checks = [row("up", 3.0, [None, 2.0]), row("zero", -0.5, [0.0, None])]
    assert b97.checklist_key([checks, checks], 0.0)[:4] == (2, 4, pytest.approx(1.0), 2.0)


def test_a_nan_checklist_value_is_a_miss_of_size_one():
    """A nan checklist value is a miss of size one."""
    checks = [row("nan", float("nan"), [0.0, 1.0])]
    assert b97.checklist_key([checks, checks], 0.0)[:4] == (1, 2, 1.0, 2.0)


def test_unjudged_rows_do_not_count():
    """Unjudged rows do not count."""
    checks = [row("info", 99.0, None, ok=None), row("noband", 99.0, None, ok=True)]
    assert b97.checklist_key([checks, checks], 0.0)[:4] == (0, 0, 0.0, 0.0)


# ------------------------------------------------------------------ improvement


@pytest.mark.parametrize(
    "key, expected",
    [
        ((5, 6), True),  # worst stream equal, total down by one: one stream may worsen
        ((4, 7), False),  # worst stream better but the total did not drop
        ((5, 7), False),  # total not lower
        ((6, 5), False),  # worst stream worse
        ((2, 2), True),
    ],
)
def test_an_improvement_keeps_the_worst_stream_and_drops_one_miss(key, expected):
    """B97: measured against S97's 2/5 (worst 5, total 7)."""
    assert b97.improves(key + (0.0, 0.0, 0.0), (5, 7, 0.0, 0.0, 0.0)) is expected


# ------------------------------------------------------------------ moves


def test_compensation_scales_each_layer_template_by_the_mean_ratio():
    """f_l is the mean over the streams of base / new; only that layer's template moves."""
    lower, upper = bounds()
    P = vector()
    base = [dict.fromkeys(b97.LAYERS, 1.0), dict.fromkeys(b97.LAYERS, 1.0)]
    new = [dict.fromkeys(b97.LAYERS, 2.0), dict.fromkeys(b97.LAYERS, 1.0)]
    moved = b97.compensate(P, base, new, lower, upper)
    template = slice(b97.TEMPLATE_START, b97.TEMPLATE_START + 5 * b97.TEMPLATE_LENGTH)
    assert np.allclose(moved[template], 2.0 * 0.75)
    outside = np.ones(DIM, bool)
    outside[template] = False
    assert np.array_equal(moved[outside], P[outside])


def test_compensation_skips_a_layer_with_no_infections_and_clips_to_bounds():
    """Compensation skips a layer with no infections and clips to bounds."""
    lower, upper = bounds()
    P = vector()
    base = [dict.fromkeys(b97.LAYERS, 1.0)] * 2
    new = [dict.fromkeys(b97.LAYERS, 0.1), dict.fromkeys(b97.LAYERS, 0.1)]
    new[1] = {**new[1], "school": 0.0}
    moved = b97.compensate(P, base, new, lower, upper)
    household = slice(70, 95)
    school = slice(95, 120)
    assert np.allclose(moved[household], 10.0)  # 2.0 x 10 = 20, clipped to the upper bound
    assert np.array_equal(moved[school], P[school])


def test_interpolation_moves_the_workplace_block_toward_the_donor_only():
    """Interpolation moves the workplace block toward the donor only."""
    lower, upper = bounds()
    P, donor = vector(), np.full(DIM, 6.0)
    moved = b97.interpolate(P, donor, 0.25, lower, upper)
    assert np.allclose(moved[14:21], 3.0)
    rest = np.ones(DIM, bool)
    rest[14:21] = False
    assert np.array_equal(moved[rest], P[rest])


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_every_move_keeps_bounds_fixed_parameters_and_p35(seed):
    """Whatever is proposed stays inside the bounds and leaves P[35] and fixed values alone."""
    lower, upper = bounds()
    rng = np.random.default_rng(seed)
    P = vector()
    donors = [np.full(DIM, 9.0), np.full(DIM, 1.0)]
    kind, moved = b97.propose(P, donors, lower, upper, rng, remaining=10)
    assert kind in {"p40", "interpolate", "perturb"}
    assert np.all(moved >= lower) and np.all(moved <= upper)
    assert moved[35] == P[35] and moved[39] == P[39]
    if kind == "p40":
        assert b97.P40_RANGE[0] <= moved[40] <= b97.P40_RANGE[1]
        assert np.array_equal(np.delete(moved, 40), np.delete(P, 40))


def test_with_one_evaluation_left_the_p40_move_is_not_drawn():
    """The P[40] move needs two evaluations; with one left it is redrawn among the others."""
    lower, upper = bounds()
    kinds = {
        b97.propose(
            vector(), [np.full(DIM, 9.0)], lower, upper, np.random.default_rng(s), remaining=1
        )[0]
        for s in range(200)
    }
    assert kinds == {"interpolate", "perturb"}


def test_the_move_probabilities_are_the_fixed_ones():
    """The move probabilities are the fixed ones."""
    lower, upper = bounds()
    kinds = [
        b97.propose(
            vector(), [np.full(DIM, 9.0)], lower, upper, np.random.default_rng(s), remaining=10
        )[0]
        for s in range(3000)
    ]
    share = {k: kinds.count(k) / len(kinds) for k in set(kinds)}
    assert share["p40"] == pytest.approx(0.2, abs=0.03)
    assert share["interpolate"] == pytest.approx(0.2, abs=0.03)
    assert share["perturb"] == pytest.approx(0.6, abs=0.03)


# ------------------------------------------------------------------ search


def fake_evaluate(target):
    """Score = distance of P[0] to target; the infections per index do not change."""

    def evaluate(P):
        d = abs(P[0] - target)
        return (int(d > 0.5), 0, d, 0.0, 0.0), [dict.fromkeys(b97.LAYERS, 1.0)] * 2

    return evaluate


def test_the_search_spends_exactly_its_budget_and_counts_p40_twice():
    """The search spends exactly its budget and counts p40 twice."""
    lower, upper = bounds()
    result = b97.search(
        vector(),
        fake_evaluate(5.0),
        [np.full(DIM, 9.0)],
        lower,
        upper,
        budget=40,
        rng=np.random.default_rng(97),
    )
    spent = sum(2 if h["kind"] == "p40" else 1 for h in result["history"])
    assert spent == 40
    assert any(h["kind"] == "p40" for h in result["history"])


def test_the_search_accepts_only_strict_improvements():
    """The search accepts only strict improvements."""
    lower, upper = bounds()
    result = b97.search(
        vector(),
        fake_evaluate(5.0),
        [np.full(DIM, 9.0)],
        lower,
        upper,
        budget=60,
        rng=np.random.default_rng(1),
    )
    keys = [tuple(a["key"]) for a in result["accepted"]]
    assert all(later < earlier for earlier, later in zip(keys, keys[1:], strict=False))
    assert all(tuple(a["key"]) < tuple(result["start_key"]) for a in result["accepted"])


def test_a_zero_budget_returns_the_start_alone():
    """A zero budget returns the start alone."""
    lower, upper = bounds()
    result = b97.search(
        vector(),
        fake_evaluate(5.0),
        [np.full(DIM, 9.0)],
        lower,
        upper,
        budget=0,
        rng=np.random.default_rng(1),
    )
    assert result["accepted"] == [] and result["history"] == []


def test_the_search_refuses_no_donors():
    """The search refuses no donors."""
    lower, upper = bounds()
    with pytest.raises(ValueError):
        b97.search(
            vector(), fake_evaluate(5.0), [], lower, upper, budget=5, rng=np.random.default_rng(1)
        )


# ------------------------------------------------------------------ shortlist and choice


def accepted(values_keys):
    """Accepted."""
    return [{"vector": np.full(3, v).tolist(), "key": k} for v, k in values_keys]


def test_the_shortlist_is_the_start_and_the_five_best_distinct_accepted():
    """The shortlist is the start and the five best distinct accepted."""
    start = np.zeros(3)
    acc = accepted(
        [(1, (3,)), (2, (2,)), (2, (2,)), (3, (1,)), (4, (0,)), (5, (4,)), (6, (5,)), (0, (9,))]
    )
    names = b97.shortlist(start, acc)
    vectors = [v[0] for v in names]
    assert vectors[0] == 0.0  # S97 first
    assert vectors[1:] == [4.0, 3.0, 2.0, 1.0, 5.0]  # best key first, duplicate and start dropped


def test_the_shortlist_with_nothing_accepted_is_the_start():
    """The shortlist with nothing accepted is the start."""
    assert [list(v) for v in b97.shortlist(np.zeros(3), [])] == [[0.0, 0.0, 0.0]]


def test_the_choice_list_is_s97_and_at_most_two_improvements():
    """The choice list is s97 and at most two improvements."""
    base = (5, 7, 1.0, 1.0, 1.0)
    rows = [
        {"index": 0, "key": base},
        {"index": 1, "key": (5, 6, 0.5, 0.5, 1.0)},
        {"index": 2, "key": (4, 5, 0.5, 0.5, 1.0)},
        {"index": 3, "key": (3, 4, 0.5, 0.5, 1.0)},
        {"index": 4, "key": (6, 6, 0.1, 0.1, 1.0)},  # worst stream worse: not an improvement
    ]
    assert b97.choice_list(rows) == [0, 3, 2]


def test_without_an_improvement_the_choice_list_is_empty():
    """B97: S97 is locked directly and 302 is not run."""
    rows = [{"index": 0, "key": (5, 7, 1.0, 1.0, 1.0)}, {"index": 1, "key": (5, 7, 0.1, 0.1, 0.1)}]
    assert b97.choice_list(rows) == []


def test_the_choice_on_302_breaks_ties_for_s97():
    """302 ranks misses, size, then screening cost, then S97 first."""
    rows = [
        {"index": 0, "misses": 3, "size": 1.0, "cost": 2.0},
        {"index": 5, "misses": 3, "size": 1.0, "cost": 2.0},
        {"index": 7, "misses": 3, "size": 1.0, "cost": 1.0},
    ]
    assert b97.choose(rows) == 7
    assert b97.choose(rows[:2]) == 0
    assert b97.choose([{"index": 5, "misses": 2, "size": 9.0, "cost": 9.0}] + rows) == 5
