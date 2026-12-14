# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B111: the local health care adjustment of a recalibrated vector, 27 grid points."""

from __future__ import annotations

import numpy as np
import pytest

from covsyn.calibration import health_care_refit as hr


def box():
    """A vector between distinct lower and upper bounds."""
    lo, hi = np.zeros(212), np.full(212, 10.0)
    return np.full(212, 4.0), lo, hi


def test_grid_point_zero_is_the_vector_itself():
    """(0, 0, 0) leaves every parameter where the calibration put it."""
    v0, lo, hi = box()
    assert np.array_equal(hr.grid_point(v0, lo, hi, 0, 0, 0), v0)


def test_grid_point_moves_contacts_and_day_rates_up_and_late_rates_down():
    """a: P[21] to its upper bound; b: P[145:165] up; c: P[165:170] towards the lower bound."""
    v0, lo, hi = box()
    v = hr.grid_point(v0, lo, hi, 1.0, 0.5, 1.0)
    assert v[21] == 10.0
    assert np.all(v[145:165] == 7.0)
    assert np.all(v[165:170] == 0.0)
    untouched = np.r_[0:21, 22:145, 170:212]
    assert np.array_equal(v[untouched], v0[untouched])


def test_the_grid_has_27_points_in_the_original_order():
    """Three levels of three knobs, a slowest, as itertools.product ordered them."""
    points = list(hr.grid())
    assert len(points) == 27 and points[0] == (0.0, 0.0, 0.0) and points[1] == (0.0, 0.0, 0.5)
    assert points[-1] == (1.0, 1.0, 1.0)


def test_best_takes_the_lowest_mean_and_the_first_of_a_tie():
    """The lowest mean wins; a tie goes to the earlier grid point."""
    assert hr.best([3.0, 1.0, 1.0, 2.0]) == (1, 2)


def test_best_of_no_points_raises():
    """An empty grid has no best point."""
    with pytest.raises(ValueError):
        hr.best([])


def test_a_vector_of_the_wrong_length_is_refused():
    """The adjustment indexes the v2 box, so the vector must be 212 long."""
    lo, hi = np.zeros(212), np.ones(212)
    with pytest.raises(ValueError, match="212"):
        hr.grid_point(np.zeros(209), lo, hi, 0, 0, 0)


@pytest.mark.parametrize(
    "settings",
    [
        {"hospital_rules": "b103"},
        {"hospital_rules": "b109a", "cheng_health_care_attack": "omitted"},
        {"hospital_rules": "b109a", "icu_infectious": "shedding"},
        {},
    ],
)
def test_a_run_calibrated_under_other_settings_is_refused(tmp_path, settings):
    """The grid is scored under b109a, the model ICU rule and the charged Cheng term only."""
    import json

    (tmp_path / "config.json").write_text(json.dumps({"settings": settings}))
    with pytest.raises(ValueError, match="settings"):
        hr.check_run_settings(tmp_path)


def test_a_b109a_run_with_the_default_objective_is_accepted(tmp_path):
    """The B109 A recalibration's record."""
    import json

    (tmp_path / "config.json").write_text(
        json.dumps({"settings": {"hospital_rules": "b109a", "icu_infectious": "model"}})
    )
    hr.check_run_settings(tmp_path)
