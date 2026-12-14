# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""The vectors of the health care and asymptomatic sensitivity tests (B108, B109).

Expected values are those of the original study scripts of 2026-12-09 and 12-10.
"""

from __future__ import annotations

import numpy as np
import pytest

from covsyn.validation import sensitivity_vectors as sv


def base() -> np.ndarray:
    """A 212-long calibrated vector with distinct values."""
    return np.linspace(0.001, 0.9, 212)


def test_asymptomatic_variant_appends_its_mode_and_sets_the_share():
    """B108: tail (1, 0, mode); P[195] is the asymptomatic share."""
    v, _ = sv.variant(base(), "asymptomatic", mode=2, share=0.5)
    assert v.shape == (215,)
    assert v[212:].tolist() == [1.0, 0.0, 2.0]
    assert v[195] == 0.5
    assert np.array_equal(np.delete(v[:212], 195), np.delete(base(), 195))


def test_asymptomatic_variant_without_a_share_keeps_the_fitted_one():
    """The baseline of the scan, base_0_own, keeps the vector's own share."""
    v, _ = sv.variant(base(), "asymptomatic", mode=0)
    assert v[195] == base()[195]
    assert v[212:].tolist() == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("mode", [0, 2, 3])
def test_revisit_variant_sets_the_revisit_mode(mode):
    """B109 screen: tail (1, mode, 0), the rest unchanged."""
    v, _ = sv.variant(base(), "revisit", mode=mode)
    assert v[212:].tolist() == [1.0, float(mode), 0.0]
    assert np.array_equal(v[:212], base())


def test_attack_scale_multiplies_the_health_care_attack_rates_and_caps_them_at_1():
    """B109 attack rates x c: P[145:170] * c, capped at 1, under the revisit rule."""
    p = base()
    p[150] = 0.6
    v, note = sv.variant(p, "attack-scale", scale=4.0)
    expected = np.minimum(p[145:170] * 4.0, 1.0)
    assert np.allclose(v[145:170], expected)
    assert v[212:].tolist() == [1.0, 2.0, 0.0]
    assert note == f"capped {int((p[145:170] * 4.0 > 1).sum())}"
    assert np.array_equal(v[:145], p[:145]) and np.array_equal(v[170:212], p[170:])


@pytest.mark.parametrize(
    ("which", "contacts", "attack"),
    [("contacts", True, False), ("attack", False, True), ("both", True, True)],
)
def test_upper_bound_variant_moves_the_named_parameters_to_the_box(which, contacts, attack):
    """B109 upper bounds: P[21] (contacts) and/or P[145:170] (attack rates) at the box's upper."""
    upper = np.full(212, 7.0)
    v, _ = sv.variant(base(), "upper-bound", which=which, upper=upper)
    assert bool(v[21] == 7.0) is contacts
    assert bool(np.all(v[145:170] == 7.0)) is attack
    assert v[212:].tolist() == [1.0, 2.0, 0.0]


def test_a_vector_that_is_not_212_long_is_refused():
    """The switches are P[212..214], so the base must be the v2 box's 212 entries."""
    with pytest.raises(ValueError, match="212"):
        sv.variant(np.zeros(209), "revisit", mode=2)


def test_an_unknown_variant_is_refused():
    """A typo must not silently produce the base vector."""
    with pytest.raises(ValueError, match="variant"):
        sv.variant(base(), "revisits", mode=2)


def test_an_empty_vector_is_refused():
    """Empty input is a wrong file, not a vector."""
    with pytest.raises(ValueError, match="212"):
        sv.variant(np.zeros(0), "revisit", mode=2)


def test_a_firefly_file_round_trips_with_its_index_and_cost(tmp_path):
    """Files keep the row index and the cost around the parameters, as firefly_best.txt does."""
    src = tmp_path / "firefly_best.txt"
    np.savetxt(src, np.concatenate([[3.0], base(), [12.5]])[None, :])
    p, index, cost = sv.read_vector(src)
    assert index == 3.0 and cost == 12.5 and np.array_equal(p, base())
    out = tmp_path / "out" / "firefly_best.txt"
    sv.write_vector(out, np.concatenate([p, [1.0, 2.0, 0.0]]), index, cost)
    row = np.loadtxt(out, ndmin=2)[0]
    assert row[0] == 3.0 and row[-1] == 12.5 and row.shape == (217,)


def test_read_vector_takes_the_lowest_cost_row_as_the_simulator_does(tmp_path):
    """data_synthesis_main simulates the lowest-cost row; a tie goes to the first."""
    src = tmp_path / "firefly_best.txt"
    rows = np.array([
        np.concatenate([[0.0], np.full(212, 0.1), [5.0]]),
        np.concatenate([[1.0], np.full(212, 0.2), [3.0]]),
        np.concatenate([[2.0], np.full(212, 0.3), [3.0]]),
    ])
    np.savetxt(src, rows)
    p, index, cost = sv.read_vector(src)
    assert index == 1.0 and cost == 3.0 and np.all(p == 0.2)
