# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""The closure refit of B110 (Task 10 + F1), moved from a build script into the package.

The refit moves each closure Gamma's shape and scale together along t in [-1, 1], towards
(9, 6) for t > 0 and (1, 0.8) for t < 0, and bisects t towards a target mean. These tests fix
that geometry, the bisection rule and the vector file layout, which must stay as they were
when the five published vectors were refitted.
"""

import numpy as np
import pytest

from covsyn.calibration import closure_refit as cf


def test_targets_are_the_e91_e93_centres():
    """The targets and the seed block are those of the published refit."""
    assert cf.TARGET == {"asym": (46, 24.0), "sym": (52, 27.0), "icu": (55, 36.5)}
    assert (cf.SEED0, cf.N, cf.STEPS) == (800_000_000, 3000, 10)


@pytest.mark.parametrize(
    "t, expected",
    [
        (0.0, (2.0, 3.0)),
        (1.0, (9.0, 6.0)),
        (-1.0, (1.0, 0.8)),
        (0.5, (5.5, 4.5)),
        (-0.5, (1.5, 1.9)),
    ],
)
def test_place_moves_shape_and_scale_together(t, expected):
    """Shape and scale move the same fraction towards one bound; nothing else moves."""
    base = np.zeros(60)
    base[52], base[53] = 2.0, 3.0
    P = base.copy()
    cf.place(P, base, 52, t)
    assert (P[52], P[53]) == pytest.approx(expected)
    others = np.delete(np.arange(60), [52, 53])
    assert np.array_equal(P[others], base[others])


@pytest.mark.parametrize("t", [1.0001, -1.5, np.nan])
def test_place_refuses_t_outside_the_line(t):
    """A position off the line is refused instead of extrapolated."""
    base = np.ones(60)
    with pytest.raises(ValueError):
        cf.place(base.copy(), base, 46, t)


def test_bisect_moves_the_bound_on_the_side_of_the_miss():
    """A short closure raises the lower end; a long or exact one lowers the upper end."""
    # Measured below the target: the closure must lengthen, so the lower end moves up.
    assert cf.bisect(-1.0, 1.0, 0.0, measured=20.0, target=24.0) == (0.0, 1.0)
    # At or above the target: the upper end moves down.
    assert cf.bisect(-1.0, 1.0, 0.0, measured=24.0, target=24.0) == (-1.0, 0.0)
    assert cf.bisect(-1.0, 0.0, -0.5, measured=30.0, target=24.0) == (-1.0, -0.5)


def test_vector_file_keeps_its_first_and_last_columns(tmp_path):
    """Only the parameters of the first row change in the written file."""
    row = np.arange(2 * 210, dtype=float).reshape(2, 210)
    src = tmp_path / "firefly_best.txt"
    np.savetxt(src, row)
    P = cf.read_parameters(src)
    assert np.array_equal(P, row[0, 1:-1])
    P[46] = -7.0
    out = cf.write_fit(tmp_path / "out", 3, src, P)
    fit = np.loadtxt(out, ndmin=2)
    assert out == tmp_path / "out" / "r3_fit" / "param" / "firefly_best.txt"
    assert fit[0, 47] == -7.0
    assert np.array_equal(fit[:, 0], row[:, 0]) and np.array_equal(fit[:, -1], row[:, -1])
    assert np.array_equal(fit[1], row[1])


def test_read_parameters_refuses_an_empty_file(tmp_path):
    """An empty vector file is an error, not an empty vector."""
    empty = tmp_path / "firefly_best.txt"
    empty.write_text("")
    with pytest.raises(ValueError):
        cf.read_parameters(empty)


def test_main_needs_at_least_one_vector():
    """The command line needs at least one vector."""
    with pytest.raises(SystemExit):
        cf.main(["out", "4"])
