# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""The supplementary parameter table of the main model (208 parameters)."""

from __future__ import annotations

import numpy as np
import pytest

from covsyn.validation import parameter_table as pt

N = 208


def run_file(path, values, cost, extra_row=None):
    """A firefly_best.txt: (row index, parameters..., cost) per row."""
    rows = [np.concatenate([[0.0], values, [cost]])]
    if extra_row is not None:
        rows.append(np.concatenate([[1.0], extra_row[0], [extra_row[1]]]))
    np.savetxt(path, np.array(rows))
    return path


def test_every_parameter_has_one_description():
    """Indices 0-207 each appear once, with a symbol and a description."""
    assert [p.index for p in pt.PARAMETERS] == list(range(N))
    assert all(p.symbol and p.description for p in pt.PARAMETERS)


def test_known_positions_match_the_simulator():
    """Spot checks against data_synthesis_main and data_synthesize."""
    by_index = {p.index: p for p in pt.PARAMETERS}
    assert "health care" in by_index[21].description
    assert "shift" in by_index[28].description
    assert "latent" in by_index[37].description and "shape" in by_index[37].description
    assert "pre-onset" in by_index[41].description
    assert by_index[70].group == "attack" and "household" in by_index[70].description
    assert "day 25" in by_index[194].description and "community" in by_index[194].description
    assert "without symptoms" in by_index[195].description
    assert "tracing" in by_index[207].description


def test_rows_take_the_lowest_cost_row_and_the_range_of_all_runs(tmp_path):
    """Estimate from the main result's best row; range over every run's best row."""
    lower, upper = np.zeros(N), np.full(N, 10.0)
    main = run_file(tmp_path / "r1.txt", np.full(N, 5.0), 3.0, extra_row=(np.full(N, 9.0), 1.0))
    other = run_file(tmp_path / "r2.txt", np.full(N, 2.0), 4.0)
    initial = np.vstack([np.full(N, 1.0), np.full(N, 7.0)])
    rows = pt.table_rows(
        pt.best_vector(main), [pt.best_vector(main), pt.best_vector(other)], lower, upper, initial
    )
    assert rows[0].estimate == 9.0
    assert (rows[0].run_min, rows[0].run_max) == (2.0, 9.0)
    assert (rows[0].initial_min, rows[0].initial_max) == (1.0, 7.0)
    assert not rows[0].fixed


def test_a_parameter_with_equal_bounds_is_marked_fixed():
    """Fixed values (lower == upper) are reported as fixed, without a range."""
    lower, upper = np.zeros(N), np.ones(N)
    lower[37] = upper[37] = 4.0
    v = np.full(N, 0.5)
    v[37] = 4.0
    rows = pt.table_rows(v, [v], lower, upper, np.vstack([v, v]))
    assert rows[37].fixed and not rows[36].fixed
    line = next(x for x in pt.to_latex(rows).splitlines() if x.startswith("37 &"))
    assert "fixed" in line


@pytest.mark.parametrize("bad", [N - 1, N + 1, 0])
def test_a_vector_of_the_wrong_length_is_refused(bad):
    """The table describes exactly the main model's 208 parameters."""
    v = np.zeros(bad)
    with pytest.raises(ValueError, match="208"):
        pt.table_rows(v, [v], v, v, np.vstack([v, v]))


def test_bounds_that_exclude_the_estimate_are_refused():
    """A main result outside its own bounds means the wrong bound file."""
    lower, upper = np.zeros(N), np.ones(N)
    v = np.full(N, 0.5)
    v[3] = 2.0
    with pytest.raises(ValueError, match="P\\[3\\]"):
        pt.table_rows(v, [v], lower, upper, np.vstack([v, v]))


def test_latex_has_one_line_per_parameter_and_group_headings():
    """A longtable with the 208 rows and a heading per parameter group."""
    lower, upper = np.zeros(N), np.ones(N)
    v = np.full(N, 0.25)
    text = pt.to_latex(pt.table_rows(v, [v], lower, upper, np.vstack([v, v])))
    assert text.startswith(r"\begin{longtable}") and text.rstrip().endswith(r"\end{longtable}")
    assert text.count("0.25 &") >= N
    for heading in pt.GROUP_TITLES.values():
        assert heading in text


def test_formatting_keeps_small_values_readable():
    """Attack rates near 1e-4 are not printed as 0.00, and the power of ten is typeset."""
    assert pt.number(0.000123) == r"$1.23\times10^{-4}$"
    assert pt.number(0.0123) == "0.0123"
    assert pt.number(12.345) == "12.3"
    assert pt.number(0.0) == "0"


def test_formatting_prints_large_values_in_full():
    """1000 is not printed as 1e+03 (P[36], the infectiousness cap)."""
    assert pt.number(1000.0) == "1000"
    assert pt.number(12345.6) == "12346"


def test_formatting_typesets_a_minus_sign():
    """A text hyphen is not a minus sign (the onset-to-ICU shift is negative)."""
    assert pt.number(-0.36) == "$-$0.36"
    assert pt.number(-3.1e-28) == r"$-3.10\times10^{-28}$"


def test_a_range_with_a_negative_end_reads_to():
    """'--' before a minus sign makes LaTeX's em dash and hides the sign (review 2026-12-16)."""
    assert pt._interval(-0.386, -0.0136) == "$-$0.386 to $-$0.0136"
    assert pt._interval(-0.525, 0.0) == "$-$0.525 to 0"
    assert pt._interval(0.1, 0.5) == "0.1--0.5"
    assert "---" not in pt._interval(-0.526, -3.1e-28)


def test_a_value_rounded_just_past_its_bound_is_accepted():
    """firefly_best.txt keeps 7 decimals, so a value at its bound can be 5e-8 outside."""
    lower, upper = np.zeros(N), np.ones(N)
    lower[71] = 0.004235945496552219
    v = np.full(N, 0.5)
    v[71] = 0.0042359
    assert pt.table_rows(v, [v], lower, upper, np.vstack([v, v]))[71].estimate == 0.0042359


def test_latex_carries_the_caption_and_label():
    """The caption and label go in the longtable's first rows, where LaTeX needs them."""
    v = np.full(N, 0.25)
    text = pt.to_latex(
        pt.table_rows(v, [v], np.zeros(N), np.ones(N), np.vstack([v, v])),
        caption="All parameters.",
        label="tab:parameters",
    )
    first = text.splitlines()[:3]
    assert r"\caption{All parameters.}\label{tab:parameters} \\" in first


def test_the_description_column_is_ragged_right():
    """One backslash per command: a doubled one is a LaTeX line break."""
    v = np.full(N, 0.25)
    head = pt.to_latex(pt.table_rows(v, [v], np.zeros(N), np.ones(N), np.vstack([v, v])))
    first = head.splitlines()[0]
    assert r">{\raggedright\arraybackslash}" in first and r"\\raggedright" not in first


def test_the_death_delay_is_described_from_infection():
    """P[58] and P[59] are the infection-to-death Gamma (data_synthesis_main), not from ICU."""
    described = {p.index: p.description for p in pt.PARAMETERS}
    assert described[58].startswith("infection to death")
    assert described[59].startswith("infection to death")


def test_negative_bounds_read_to_in_the_table():
    """The bounds use the same separator as the ranges: no em dash before a minus sign."""
    v = np.full(N, 0.5)
    lower, upper = np.zeros(N), np.ones(N)
    lower[51], upper[51], v[51] = -0.526, -3.1e-28, -0.36
    text = pt.to_latex(pt.table_rows(v, [v], lower, upper, np.vstack([v, v])))
    line = next(x for x in text.splitlines() if x.startswith("51 &"))
    assert line.endswith(r"$-$0.526 to $-3.10\times10^{-28}$ \\")


def test_the_isolation_delay_is_described_as_symptom_driven_isolation():
    """P[43-45] are symptom_to_isolation_gamma: a candidate isolation day, not confirmation."""
    described = {p.index: p.description for p in pt.PARAMETERS}
    for index in (43, 44, 45):
        assert described[index].startswith("onset to symptom-driven isolation")
        assert "confirmation" not in described[index]


def test_the_community_shift_has_the_symbol_of_the_methods():
    """P[28] is the shift s of the community power law, written s in Eq (community)."""
    by_index = {p.index: p for p in pt.PARAMETERS}
    assert by_index[28].symbol == "$s$"
    assert by_index[27].symbol == "$w_{C}$"
