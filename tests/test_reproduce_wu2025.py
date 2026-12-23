# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""The pieces of the CovSyn-paper figures that were wrong in the notebooks (finding E90)."""

from __future__ import annotations

import numpy as np
import pytest

from covsyn.figures import reproduce_wu2025 as wu


def _case(day: float, incubation: float) -> dict:
    return {"infection_day": day, "incubation_period": incubation}


def test_serial_interval_is_the_onset_difference_not_the_generation_time() -> None:
    """Serial interval is the onset difference not the generation time."""
    courses = [_case(0, 5), _case(3, 2), _case(4, np.nan)]
    digraph = np.array(
        [["nan", "1", "0", "nan"], ["1", "2", "3", "household"], ["2", "3", "4", "school"]],
        dtype="<U32",
    )
    generation, serial = wu.transmission_intervals(courses, digraph)
    assert generation == [3, 1]  # every edge, the last one included
    assert serial == [0]  # onset 5 -> 5; the asymptomatic case has none


def test_time_shift_recovers_a_known_delay() -> None:
    """Time shift recovers a known delay."""
    simulated = np.cumsum(np.r_[np.zeros(20), np.ones(20), np.zeros(40)])
    observed = simulated[12:]  # the same curve, 12 days earlier on its own axis
    observed = np.pad(observed, (0, len(simulated) - len(observed)), mode="edge")
    assert wu.best_time_shift(observed, simulated) == 12


def test_still_in_state_counts_cases_whose_duration_reaches_the_day() -> None:
    """Still in state counts cases whose duration reaches the day."""
    np.testing.assert_allclose(
        wu.still_in_state(np.array([0.0, 2.0, 2.0, 5.0]), 4), [1.0, 0.75, 0.75, 0.25]
    )


def test_a_run_with_compacted_case_ids_is_skipped_not_mispaired() -> None:
    """Case ids that no longer match list positions give no intervals."""
    courses = [_case(0, 5), _case(3, 2)]
    digraph = np.array([["nan", "1", "0", "nan"], ["1", "3", "3", "household"]], dtype="<U32")
    assert wu.transmission_intervals(courses, digraph) == ([], [])


def _optimizer_run(directory, rotated: bool) -> None:
    """The four result files of a 5-firefly, 3-parameter run; under B81 best is the final."""
    rng = np.random.default_rng(0)
    pop, dim = 5, 3
    np.savetxt(directory / "bound.txt", np.array([np.zeros(dim), np.ones(dim)]))
    np.savetxt(
        directory / "firefly_result_first_initial_guess.txt",
        np.column_stack([rng.random((pop, dim)), rng.random(pop) + 2]),
    )
    final = np.column_stack([rng.random((pop, dim)), rng.random(pop) + 1])
    np.savetxt(directory / "firefly_result.txt", final)
    iteration = np.full(pop, 500.0) if rotated else rng.integers(100, 500, pop).astype(float)
    best = final if rotated else np.column_stack([rng.random((pop, dim)), rng.random(pop) + 1])
    np.savetxt(directory / "firefly_best.txt", np.column_stack([iteration, best]))
    np.savetxt(
        directory / "firefly_worst.txt",
        np.column_stack([np.full(pop, 50.0), rng.random((pop, dim)), rng.random(pop) + 3]),
    )


def test_a_b81_run_draws_no_separate_best_stage(tmp_path, monkeypatch) -> None:
    """Under B81 firefly_best.txt is the final population, so Best would repeat Final (F2)."""
    plotted = []
    original = wu.plt.Axes.plot

    def spy(self, *args, **kwargs):
        plotted.append(kwargs.get("label"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(wu.plt.Axes, "plot", spy)
    for rotated in (True, False):
        run = tmp_path / f"run_{rotated}"
        run.mkdir()
        _optimizer_run(run, rotated)
        plotted.clear()
        best = np.loadtxt(run / "firefly_best.txt")
        assert wu.best_repeats_final(best, np.loadtxt(run / "firefly_result.txt")) is rotated
        wu.fig4(run, run, evaluate=False)
        assert _is_png(run / wu.FIG4_OUTPUTS["figure"])
        assert ("Best fireflies" in plotted) is not rotated


def test_a_b81_run_with_a_failed_evaluation_still_repeats_its_final():
    """A NaN cost from a failed evaluation must not bring the duplicate Best stage back."""
    final = np.array([[0.1, 0.2, 1.5], [0.3, 0.4, np.nan]])
    best = np.column_stack([np.full(2, 500.0), final])
    assert wu.best_repeats_final(best, final)


def test_a_converged_pre_b81_run_keeps_its_best_stage():
    """Bests equal to the final positions, but reached at different iterations: not B81."""
    final = np.array([[0.1, 0.2, 1.5], [0.3, 0.4, 2.5]])
    best = np.column_stack([np.array([120.0, 340.0]), final])
    assert not wu.best_repeats_final(best, final)


@pytest.fixture
def stub_objective(monkeypatch):
    """fast_cost stand-in: the total and every part are functions of the vector.

    cost_parts.LAST is filled in place, as its module requires, and its contents are restored
    afterwards, so the stub's parts never reach a later test.
    """
    from covsyn.calibration import cost_parts, fast_cost

    parts = [key for key, _ in wu.COST_PARTS[:-1]]
    saved = dict(cost_parts.LAST)

    def cost_function(vector, *args):
        cost_parts.LAST.clear()
        cost_parts.LAST.update({key: float(np.sum(vector)) + i for i, key in enumerate(parts)})
        return float(np.sum(vector))

    monkeypatch.setattr(fast_cost, "init_worker", lambda *a: None)
    monkeypatch.setattr(fast_cost, "cost_function", cost_function)
    yield
    cost_parts.LAST.clear()
    cost_parts.LAST.update(saved)


def _is_png(path):
    with open(path, "rb") as f:
        return f.read(8) == b"\x89PNG\r\n\x1a\n"


def _first_column(path):
    return path.read_text().splitlines()[0].split(",")[0]


def test_cost_parts_are_recomputed_even_when_a_previous_table_exists(tmp_path, stub_objective):
    """No cache: a table left by an earlier run is replaced, its total and every part."""
    table = tmp_path / "wu2025_fig4_cost_parts.csv"
    stale = {"stage": "Final", "firefly": 0, "total": 999.0}
    stale.update({key: 999.0 for key, _ in wu.COST_PARTS[:-1]})
    wu._write_csv(table, [stale])
    rows = wu.evaluate_cost_parts({"Final": np.array([[1.0, 2.0]])}, table, workers=1)
    assert rows[0]["total"] == 3.0
    assert [rows[0][key] for key, _ in wu.COST_PARTS[:-1]] == [
        3.0 + i for i in range(len(wu.COST_PARTS) - 1)
    ]
    assert "999" not in table.read_text()


def test_fig4_replaces_an_earlier_run_s_outputs_when_it_evaluates(tmp_path, stub_objective):
    """With evaluation, fig4 writes its own figure and tables over an earlier run's."""
    run = tmp_path / "run"
    run.mkdir()
    _optimizer_run(run, rotated=True)
    out = tmp_path / "figures"
    out.mkdir()
    for name in wu.FIG4_OUTPUTS.values():
        (out / name).write_text("another run")
    wu.fig4(run, out, evaluate=True)
    assert _is_png(out / wu.FIG4_OUTPUTS["figure"])
    assert _first_column(out / wu.FIG4_OUTPUTS["cost_parts"]) == "stage"
    assert _first_column(out / wu.FIG4_OUTPUTS["reproducibility"]) == "stage"


def test_fig4_without_evaluation_removes_an_earlier_run_s_tables(tmp_path):
    """Without evaluation, an earlier run's tables go and the figure is this run's."""
    run = tmp_path / "run"
    run.mkdir()
    _optimizer_run(run, rotated=False)
    out = tmp_path / "figures"
    out.mkdir()
    for name in wu.FIG4_OUTPUTS.values():
        (out / name).write_text("another run")
    wu.fig4(run, out, evaluate=False)
    assert _is_png(out / wu.FIG4_OUTPUTS["figure"])
    assert not (out / wu.FIG4_OUTPUTS["cost_parts"]).exists()
    assert not (out / wu.FIG4_OUTPUTS["reproducibility"]).exists()


def test_fig4_on_a_directory_it_cannot_draw_still_clears_the_earlier_outputs(tmp_path):
    """The clean-up comes before reading the run, so even this failure leaves nothing stale."""
    out = tmp_path / "figures"
    out.mkdir()
    for name in wu.FIG4_OUTPUTS.values():
        (out / name).write_text("another run")
    with pytest.raises(OSError):
        wu.fig4(tmp_path / "not_a_run", out, evaluate=False)
    assert not any((out / name).exists() for name in wu.FIG4_OUTPUTS.values())


def test_fig4_that_fails_leaves_no_earlier_run_s_figure(tmp_path, monkeypatch):
    """A failure after the clean-up must not leave another run's figure without its tables."""
    from covsyn.calibration import fast_cost

    def broken(*args):
        raise RuntimeError("worker crashed")

    monkeypatch.setattr(fast_cost, "init_worker", lambda *a: None)
    monkeypatch.setattr(fast_cost, "cost_function", broken)
    run = tmp_path / "run"
    run.mkdir()
    _optimizer_run(run, rotated=True)
    out = tmp_path / "figures"
    out.mkdir()
    for name in wu.FIG4_OUTPUTS.values():
        (out / name).write_text("another run")
    with pytest.raises(RuntimeError):
        wu.fig4(run, out, evaluate=True)
    assert not any((out / name).exists() for name in wu.FIG4_OUTPUTS.values())


def test_fig7_counts_only_local_cases_of_a_seeded_run():
    """Fig 7 compares Taiwan's local cases, so imported seeds are dropped (B66 seeds them).

    A local seed of unknown source is itself a local case, as compare_first_wave counts it.
    """
    from covsyn.figures.reproduce_wu2025 import local_cases_only

    courses = [
        {"seed_type": "imported"},
        {"seed_type": "local_unknown"},
        {"seed_type": None},
        {"seed_type": "imported"},
    ]
    contacts = ["c0", "c1", "c2", "c3"]
    kept_courses, kept_contacts = local_cases_only(courses, contacts)
    assert [c["seed_type"] for c in kept_courses] == ["local_unknown", None]
    assert kept_contacts == ["c1", "c2"]


def test_fig7_keeps_every_case_of_a_run_without_seed_types():
    """Runs from before B66 carry no seed types; every case is local, as the paper had it."""
    from covsyn.figures.reproduce_wu2025 import local_cases_only

    courses = [{"infection_day": 0}, {"infection_day": 3}]
    assert local_cases_only(courses, ["a", "b"]) == (courses, ["a", "b"])


def test_fig7_local_filter_accepts_an_empty_run():
    """An empty run gives empty lists."""
    from covsyn.figures.reproduce_wu2025 import local_cases_only

    assert local_cases_only([], []) == ([], [])


def test_r0_bins_are_linear_from_zero_and_cover_every_run():
    """A run with R0 near 0 must not stretch a log axis to 1e-19 (Fig 3, 2026-12-12)."""
    bins = wu.r0_bins(np.array([1e-19, 0.4, 1.3, 2.75]))
    assert bins[0] == 0
    assert bins[-1] >= 2.75
    assert np.allclose(np.diff(bins), 0.1)


def test_r0_bins_of_identical_runs_still_give_one_bin():
    """Equal R0 values give at least one bin around the value."""
    bins = wu.r0_bins(np.array([1.0, 1.0]))
    assert bins[0] <= 1.0 <= bins[-1]
    assert len(bins) >= 2


def test_r0_bins_of_no_runs_raise():
    """Fig 3 without runs is an error, not an empty panel."""
    with pytest.raises(ValueError):
        wu.r0_bins(np.array([]))


def test_fig3_axis_ends_at_the_simulated_data_not_at_50_days():
    """The x axis covers the simulated values; reported ranges beyond it are cut (2026-12-13)."""
    assert wu.fig3_xlim(np.array([0.0, 3.0, 12.0]), "incubation") == (0, 12.5)
    assert wu.fig3_xlim(np.array([2.0, 9.0]), "latent") == (1, 9.5)
    assert wu.fig3_xlim(np.array([-4.0, 0.0, 19.0]), "serial") == (-4, 19.5)


def test_fig3_r0_axis_ends_at_the_last_r0_bin():
    """R0 is binned at 0.1, so its axis ends at the last bin edge, not at the reported 12.3."""
    x = np.array([0.0, 0.3, 1.04])
    assert wu.fig3_xlim(x, "R0") == (0, float(wu.r0_bins(x)[-1]))


def test_fig3_xlim_of_no_values_raises():
    """A panel without values is an error, not an empty axis."""
    with pytest.raises(ValueError):
        wu.fig3_xlim(np.array([]), "latent")


def test_scenario_observed_series_counts_the_linked_cases_from_day_zero():
    """Fig 7 (our version) compares a seed scenario with the local cases its seeds caused.

    Day 0 is the earliest seed infection; a case confirmed on day d adds one on day d, a death
    one on its death day, and a case outside the chains is not counted.
    """
    import pandas as pd

    seeds = pd.DataFrame(
        {
            "case_id": [1, 19],
            "infection_day": [0, 12],
            "infection_date": ["2020-01-09", "2020-01-21"],
        }
    )
    sources = pd.DataFrame(
        {
            "id": ["8", "19", "20", "99"],
            "infector_id": ["1", "", "19", ""],
            "confirmed": ["2020-01-28", "2020-02-03", "2020-02-15", "2020-02-01"],
        }
    )
    deaths = {19: "2020-02-15"}
    cases, died = wu.scenario_observed_series(seeds, sources, deaths, length=60)
    assert cases.sum() == 3
    assert cases[19] == 1 and cases[25] == 1 and cases[37] == 1
    assert died.sum() == 1 and died[37] == 1


def test_scenario_observed_series_of_seeds_without_chains_is_empty():
    """Seeds whose chains contain no reported local case give zero series."""
    import pandas as pd

    seeds = pd.DataFrame({"case_id": [5], "infection_day": [0], "infection_date": ["2020-01-09"]})
    sources = pd.DataFrame({"id": ["8"], "infector_id": ["1"], "confirmed": ["2020-01-28"]})
    cases, died = wu.scenario_observed_series(seeds, sources, {}, length=30)
    assert cases.sum() == 0 and died.sum() == 0 and len(cases) == 30


def test_scenario_observed_series_leaves_out_the_copied_seeds():
    """The goodness of fit scores what the model predicts: a copied course is an input (B98).

    Seed 19's recorded course is copied, so its confirmation and death are left out;
    the descendants 8 and 20 remain.
    """
    import pandas as pd

    seeds = pd.DataFrame(
        {
            "case_id": [1, 19],
            "infection_day": [0, 12],
            "infection_date": ["2020-01-09", "2020-01-21"],
        }
    )
    sources = pd.DataFrame(
        {
            "id": ["8", "19", "20", "99"],
            "infector_id": ["1", "", "19", ""],
            "confirmed": ["2020-01-28", "2020-02-03", "2020-02-15", "2020-02-01"],
        }
    )
    deaths = {19: "2020-02-15"}
    cases, died = wu.scenario_observed_series(seeds, sources, deaths, length=60, leave_out={19})
    assert cases.sum() == 2
    assert cases[19] == 1 and cases[37] == 1
    assert died.sum() == 0


def test_scenario_observed_series_keeps_a_seed_whose_course_the_model_drew():
    """Without a copied course, a local seed's confirmation is a prediction and stays."""
    import pandas as pd

    seeds = pd.DataFrame({"case_id": [19], "infection_day": [0], "infection_date": ["2020-01-21"]})
    sources = pd.DataFrame({"id": ["19"], "infector_id": [""], "confirmed": ["2020-02-03"]})
    cases, _ = wu.scenario_observed_series(seeds, sources, {}, length=30, leave_out=set())
    assert cases.sum() == 1


def test_goodness_of_fit_leaves_r2_undefined_for_a_constant_observation():
    """R2 divides by the observed variance; with none, it is undefined, not 1 or 0.

    sklearn returns 1 for a perfect and 0 for any other prediction, so an average over runs
    would only count the runs that predict zero deaths.
    """
    fit = wu.goodness_of_fit(np.zeros(10), np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0.0]))
    assert np.isnan(fit["R2"]) and np.isnan(fit["R2 (Cumulative)"])
    assert fit["RMSE"] == pytest.approx(np.sqrt(0.1))


def test_goodness_of_fit_r2_of_a_varying_observation_is_kept():
    """The original Fig 7 reproduction is unaffected: its observations vary."""
    fit = wu.goodness_of_fit(np.array([0, 1, 2, 3.0]), np.array([0, 1, 2, 3.0]))
    assert fit["R2"] == 1.0


def test_fit_rows_reports_an_undefined_r2_as_blank():
    """An undefined R2 in every run leaves the row's R2 empty instead of a number."""
    rows = wu.fit_rows(np.ones(40), np.zeros(40), np.ones((3, 40)), np.zeros((3, 40)))
    deaths = next(r for r in rows if r[""] == "daily Deaths")
    assert np.isnan(deaths["R2"]) and np.isnan(deaths["R2 lb"])
    assert deaths["RMSE"] == 0


def test_model_cases_only_drops_only_the_copied_courses():
    """A copied course (isolation_route 'observed', B98) is an input; the rest are predictions.

    A seed whose course the model drew stays, as does every other case.
    """
    courses = [
        {"seed_type": "local_unknown", "seed_case_id": 24, "isolation_route": "observed"},
        {"seed_type": "local_from_imported", "seed_case_id": 5, "isolation_route": "symptom"},
        {"seed_type": None, "isolation_route": "traced"},
        {},
    ]
    kept, kept_contacts = wu.model_cases_only(courses, ["a", "b", "c", "d"])
    assert kept == courses[1:]
    assert kept_contacts == ["b", "c", "d"]


def test_copied_seed_ids_names_the_copied_seeds():
    """The observed series leaves out the same cases as the simulated one."""
    courses = [
        {"seed_type": "local_unknown", "seed_case_id": 24, "isolation_route": "observed"},
        {"seed_type": "local_unknown", "seed_case_id": 19, "isolation_route": "symptom"},
        {"isolation_route": "traced"},
    ]
    assert wu.copied_seed_ids(courses) == {24}


def test_model_cases_only_of_an_empty_run_is_empty():
    """A run without cases has nothing to score."""
    assert wu.model_cases_only([], []) == ([], [])


def test_scenario_seed_series_counts_seeds_on_their_infection_day():
    """The dashed line of the earlier paper's Fig 7 shows the seeds' infections."""
    import pandas as pd

    seeds = pd.DataFrame({"infection_day": [0, 0, 3], "confirmed_date": ["", "", ""]})
    daily = wu.scenario_seed_series(seeds, 6)
    assert daily.tolist() == [2, 0, 0, 1, 0, 0]


def test_scenario_seed_series_drops_seeds_outside_the_window():
    """Seeds before day 0 or after the window are not drawn."""
    import pandas as pd

    seeds = pd.DataFrame({"infection_day": [-1, 2, 9]})
    assert wu.scenario_seed_series(seeds, 5).tolist() == [0, 0, 1, 0, 0]


def test_scenario_seed_series_of_no_seeds_is_empty():
    """A scenario without seeds gives a zero line."""
    import pandas as pd

    assert wu.scenario_seed_series(pd.DataFrame({"infection_day": []}), 3).tolist() == [0, 0, 0]


def test_fig7_colours_follow_the_earlier_paper():
    """Blue cases, red deaths and an orange line for the seeds, as in Wu & Nordling (2025)."""
    expected = {"cases": wu.PALETTE[0], "deaths": wu.PALETTE[3], "seeds": wu.PALETTE[1]}
    assert wu.FIG7_COLOURS == expected


def test_fit_rows_give_one_row_per_smoothing_and_series():
    """Daily, 7-day and 31-day rows for confirmed cases and deaths, as in Table 3."""
    obs = np.array([0, 1, 0, 2, 0, 0, 1, 0, 0, 0], dtype=float)
    sims = np.vstack([obs, obs])
    rows = wu.fit_rows(obs, obs, sims, sims)
    assert [r[""] for r in rows] == [
        "daily Confirmed",
        "daily Deaths",
        "weekly Confirmed",
        "weekly Deaths",
        "monthly Confirmed",
        "monthly Deaths",
    ]
    assert rows[0]["RMSE"] == 0 and rows[0]["R2"] == 1 and rows[0]["RMSE lb"] == 0


def test_fit_rows_average_the_runs_and_give_their_95_percent_range():
    """Each metric is the mean over the runs, with the 2.5th and 97.5th percentiles."""
    obs = np.array([1, 1, 1, 1], dtype=float)
    sims = np.vstack([obs + 1, obs + 3])  # RMSE 1 and 3
    row = wu.fit_rows(obs, obs, sims, sims)[0]
    assert row["RMSE"] == 2.0
    assert row["RMSE lb"] == 1.05 and row["RMSE ub"] == 2.95


def test_fit_rows_refuse_runs_of_another_length():
    """Observed and simulated series must cover the same days."""
    obs = np.zeros(5)
    with pytest.raises(ValueError, match="days"):
        wu.fit_rows(obs, obs, np.zeros((2, 4)), np.zeros((2, 5)))


def test_fit_rows_refuse_no_runs():
    """Without runs there is nothing to average."""
    obs = np.zeros(5)
    with pytest.raises(ValueError, match="runs"):
        wu.fit_rows(obs, obs, np.zeros((0, 5)), np.zeros((0, 5)))


def test_mean_wis_is_zero_inside_a_zero_width_interval_at_the_observation():
    """The interval score of a point forecast equal to the observation is 0."""
    obs = np.array([0.0, 1.0, 3.0])
    assert wu.mean_wis(obs, np.vstack([obs, obs, obs])) == 0.0


def test_mean_wis_grows_with_the_miss():
    """A forecast further from the observation scores worse (higher)."""
    obs = np.zeros(3)
    near, far = np.full((3, 3), 1.0), np.full((3, 3), 5.0)
    assert wu.mean_wis(obs, far) > wu.mean_wis(obs, near) > 0


def test_the_scenario_score_panel_names_the_single_interval_score():
    """One 95% interval and no median term: an interval score, not a (multi-interval) WIS."""
    assert wu.SCENARIO_SCORE_LABEL == "Interval score"


def test_the_daily_score_is_the_interval_score_itself():
    """One interval: the weight alpha/2 cancels, so the value is width + 40 x miss, unscaled."""
    runs = np.vstack([np.zeros(1)] * 500 + [np.full(1, 10.0)] * 500)  # 2.5% at 0, 97.5% at 10
    score = wu.interval_scores(np.array([110.0]), runs)
    assert score[0] == pytest.approx(10 + 40 * 100)


def test_the_seed_line_is_labelled_as_the_initial_infections():
    """The dashed line counts the seeds' infections, not cases, so its label says seeds."""
    assert wu.SEED_LEGEND_LABEL == "Initial infections (seeds)"


def test_save_figure_writes_a_vector_pdf_beside_the_png(tmp_path):
    """Papers include the PDF; the PNG stays for quick viewing."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    wu.save_figure(fig, tmp_path / "x.png")
    plt.close(fig)
    assert (tmp_path / "x.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (tmp_path / "x.pdf").read_bytes()[:5] == b"%PDF-"


def test_save_figure_refuses_a_name_that_is_not_png(tmp_path):
    """The PDF name is derived from the PNG name, so any other suffix is a caller error."""
    import matplotlib.pyplot as plt

    fig, _ = plt.subplots()
    with pytest.raises(ValueError):
        wu.save_figure(fig, tmp_path / "x.pdf")
    plt.close(fig)


def test_fig4_clears_an_earlier_run_s_pdf_too():
    """fig4 deletes every file in FIG4_OUTPUTS first, so the PDF must be listed."""
    assert wu.FIG4_OUTPUTS["figure_pdf"] == "wu2025_fig4_firefly_convergence.pdf"
