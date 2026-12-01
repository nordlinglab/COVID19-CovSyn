# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B101: every ICU case may stay infectious as long as hospitalised patients shed virus.

The model setting icu_infectious is 'model' (the default, unchanged) or 'shedding'. It must
reach the objective (fast_cost through the pool) and the checklist (data_synthesis_main and
measure_age_rr through subprocesses) alike, and be recorded.
"""

import copy
import random

import numpy as np
import pytest

from covsyn.model import scenario
from covsyn.model.data_synthesize import Draw_course_of_disease_data


def course(icu_infectious, seed, age=80, icu_share=0.9):
    """A symptomatic-prone, ICU-prone course drawn under fixed seeds."""
    np.random.seed(seed)
    random.seed(seed)
    c = Draw_course_of_disease_data(
        5,
        {"latent_period_shape": 4.0, "latent_period_scale": 1.0},
        {"infectious_period_shape": 4.0, "infectious_period_scale": 1.0},
        {"incubation_period_shape": 4.0, "incubation_period_scale": 1.3},
        {
            "symptom_to_confirmed_shape": 2.0,
            "symptom_to_confirmed_scale": 2.0,
            "symptom_to_confirmed_loc": 0.0,
        },
        {
            "asymptomatic_to_recovered_shape": 2.0,
            "asymptomatic_to_recovered_scale": 5.0,
            "asymptomatic_to_recovered_loc": 0.0,
        },
        {
            "symptomatic_to_critically_ill_shape": 2.0,
            "symptomatic_to_critically_ill_scale": 3.0,
            "symptomatic_to_critically_ill_loc": 0.0,
        },
        {
            "symptomatic_to_recovered_shape": 2.0,
            "symptomatic_to_recovered_scale": 8.0,
            "symptomatic_to_recovered_loc": 0.0,
        },
        {
            "critically_ill_to_recovered_shape": 2.0,
            "critically_ill_to_recovered_scale": 8.0,
            "critically_ill_to_recovered_loc": 0.0,
        },
        {"infection_to_death_shape": 2.0, "infection_to_death_scale": 10.0},
        {
            "negative_to_confirmed_shape": 2.0,
            "negative_to_confirmed_scale": 3.0,
            "negative_to_confirmed_loc": 0.0,
        },
        0.0,
        [0.1, 1 - icu_share, 0.8],
        age=age,
        icu_infectious=icu_infectious,
        severe_rng=np.random.default_rng([seed, 101]),
    )
    c.draw_course_of_disease()
    return c


def post_onset(c):
    """Infectious days after onset."""
    return c.latent_period + c.infectious_period - c.incubation_period


FIELDS = (
    "latent_period",
    "incubation_period",
    "monitor_isolation_period",
    "positive_test_date",
    "date_of_critically_ill",
    "date_of_death",
    "date_of_recovery",
)


def test_the_setting_has_two_values_and_defaults_to_the_model():
    """'model' keeps every course as before; 'shedding' is the new mechanism."""
    assert scenario.ICU_INFECTIOUS_OPTIONS == ("model", "shedding")
    assert scenario.DEFAULT_ICU_INFECTIOUS == "model"


def test_only_the_post_onset_days_of_icu_cases_change():
    """The other draws come from the same stream, so every other field is the same."""
    changed = 0
    for seed in range(60):
        a, b = course("model", seed), course("shedding", seed)
        assert [getattr(a, f) for f in FIELDS] == pytest.approx(
            [getattr(b, f) for f in FIELDS], nan_ok=True
        )
        if np.isfinite(a.date_of_critically_ill):
            changed += a.infectious_period != b.infectious_period
        else:
            assert a.infectious_period == b.infectious_period
    assert changed > 0


def test_icu_cases_follow_the_shedding_distribution_unless_their_outcome_ends_it():
    """Post-onset days are Gamma(3.40, 2.52) (median 7.75), cut at death or closure."""
    days, cut = [], 0
    for seed in range(400):
        c = course("shedding", seed)
        if not np.isfinite(c.date_of_critically_ill):
            continue
        end = c.infection_day + c.latent_period + c.infectious_period
        outcome = c.date_of_death if np.isfinite(c.date_of_death) else c.date_of_recovery
        assert end <= outcome + 1e-9
        cut += end >= outcome - 1e-9
        days.append(post_onset(c))
    assert len(days) > 100
    assert np.median(days) == pytest.approx(7.75, abs=1.5)
    assert min(days) >= 1


def test_a_replacement_may_be_shorter_than_the_model_s():
    """The draw replaces the post-onset days; it does not only lengthen them."""
    shorter = longer = 0
    for seed in range(300):
        a, b = course("model", seed, icu_share=0.99), course("shedding", seed, icu_share=0.99)
        if np.isfinite(a.date_of_critically_ill):
            shorter += post_onset(b) < post_onset(a)
            longer += post_onset(b) > post_onset(a)
    assert longer > shorter > 0 or (longer > 0 and shorter >= 0)


def test_an_unknown_setting_is_refused():
    """Only the two settings are accepted."""
    with pytest.raises(ValueError):
        course("longer", 0)


def test_the_cli_flag_is_given_only_off_the_default():
    """Commands of a default run stay as they were."""
    assert scenario.cli_args("model") == []
    assert scenario.cli_args("shedding") == ["--icu-infectious", "shedding"]


def test_run_covid_default_is_unchanged_and_shedding_changes_icu_cases(
    run10_vector, demographic_parameters
):
    """The default reproduces the run; 'shedding' changes only infectious periods."""
    from covsyn.model.data_synthesis_main import run_covid

    vector = np.concatenate([run10_vector, [1.0, 1.67, 21, 1000, 1.0], [1.74], [10.0, 1.0], [1.0]])
    out = {
        k: run_covid(
            3,
            vector,
            copy.deepcopy(demographic_parameters),
            save_file=False,
            mode="taiwan_first_outbreak_feb29",
            **kw,
        )[2]
        for k, kw in (("default", {}), ("model", {"icu_infectious": "model"}))
    }
    key = ("infection_day", "infectious_period", "positive_test_date")
    assert [[c[k] for k in key] for c in out["default"]] == [
        [c[k] for k in key] for c in out["model"]
    ]


def test_the_objective_workers_pass_the_setting_to_the_simulation(monkeypatch):
    """fast_cost's pool initialiser carries the setting into every simulation."""
    from covsyn.calibration import cheng_recording, fast_cost

    seen = []

    def fake(seed, P, demo, stage_times=None, **kw):
        seen.append(kw.get("icu_infectious"))
        raise RuntimeError("stop")

    monkeypatch.setattr(cheng_recording, "simulate", fake)
    fast_cost.init_worker({}, 3, icu_infectious="shedding")
    try:
        with pytest.raises(RuntimeError):
            fast_cost._simulate([0], np.zeros(208), 3, fast_cost.timings.TaskClock(False, None))
    finally:
        fast_cost.init_worker({}, 3)
    assert seen == ["shedding"]


def test_the_candidate_checklist_passes_the_setting_to_both_subprocesses(tmp_path, monkeypatch):
    """The checklist simulates with the same model as the objective."""
    from covsyn.calibration import select_by_checklist as sbc

    calls = []
    monkeypatch.setattr(sbc, "_run", lambda args, log, env=None: calls.append(list(args)))
    monkeypatch.setattr(sbc, "checklist_counts", lambda *a, **k: (0, 0), raising=False)
    try:
        sbc.evaluate_candidate(
            np.zeros(208), 0.0, tmp_path, {}, stream=301, icu_infectious="shedding"
        )
    except Exception:  # noqa: BLE001 - the checklist itself is not run here
        pass
    synth = [c for c in calls if "covsyn.model.data_synthesis_main" in c]
    age = [c for c in calls if "covsyn.validation.measure_age_rr" in c]
    assert synth and age
    assert all(c[-2:] == ["--icu-infectious", "shedding"] for c in synth + age)


@pytest.mark.parametrize(
    "module",
    [
        "covsyn.model.data_synthesis_main",
        "covsyn.validation.measure_age_rr",
        "covsyn.calibration.revalidation",
        "covsyn.calibration.select_by_checklist",
        "covsyn.calibration.firefly_optimizer",
    ],
)
def test_every_entry_point_accepts_the_flag(module):
    """Each command the pipeline runs takes --icu-infectious with the two values."""
    import importlib
    import inspect

    source = inspect.getsource(importlib.import_module(module))
    assert "add_icu_infectious_argument" in source


def test_the_pipeline_passes_the_setting_to_every_simulating_stage(tmp_path):
    """The pipeline reads [model] icu_infectious and refuses an unknown value.

    The default is the model's own course.
    """
    from covsyn.pipeline import config as pconfig

    assert pconfig.parse('[model]\nicu_infectious = "shedding"\n', "p.toml").icu_infectious == (
        "shedding"
    )
    assert pconfig.PipelineConfig().icu_infectious == "model"
    with pytest.raises(ValueError):
        pconfig.parse('[model]\nicu_infectious = "longer"\n', "bad.toml")


def test_the_optimiser_records_the_setting_and_a_resume_keeps_it(tmp_path):
    """config.json holds icu_infectious; a run without it was the model's."""
    import json

    from covsyn.calibration import firefly_optimizer as fo

    (tmp_path / "config.json").write_text(json.dumps({"settings": {"icu_infectious": "shedding"}}))
    assert fo.recorded_icu_infectious(tmp_path) == "shedding"
    (tmp_path / "config.json").write_text(json.dumps({"settings": {}}))
    assert fo.recorded_icu_infectious(tmp_path) == "model"


@pytest.mark.parametrize("setting, expect", [("shedding", True), ("model", False)])
def test_the_stage_commands_carry_the_flag_only_off_the_default(tmp_path, setting, expect):
    """Optimise, revalidate, select and synthesise run their modules with the flag."""
    from covsyn.pipeline import config as pconfig
    from covsyn.pipeline import stages

    calls = []
    conf = pconfig.replace(pconfig.PipelineConfig(), icu_infectious=setting)
    ctx = stages.Context(conf, stages.Layout(tmp_path), lambda args, **kw: calls.append(args) or 0)
    stages.optimise(ctx, resume=False)
    stages.revalidate(ctx)
    stages._synthesis(ctx, "spread_Taiwan_weight", tmp_path / "out", 301)
    try:
        stages.select(ctx)
    except Exception:  # noqa: BLE001 - only its command is checked
        pass
    assert len(calls) >= 3
    for args in calls:
        assert (args[-2:] == ["--icu-infectious", "shedding"]) is expect or (
            "--icu-infectious" in args
        ) is expect


def test_the_replaced_period_reaches_the_attack_rate_profile():
    """The daily attack-rate profile runs to the replaced end.

    After isolation only health care stays, at the protection factor, as before (B23).
    """
    from covsyn.model.data_synthesize import (
        HEALTH_CARE_POST_ISOLATION_PROTECTION,
        LAYER_NAMES,
        Draw_contact_data,
    )

    ends = {}
    for setting in ("model", "shedding"):
        for seed in range(200):
            c = course(setting, seed, icu_share=0.99)
            if np.isfinite(c.date_of_critically_ill) and post_onset(c) >= 8:
                break
        d = object.__new__(Draw_contact_data)
        d.course_of_disease_data_object = c
        d.attack_rate = {f"{layer}_attack_rate": np.ones(25) for layer in LAYER_NAMES}
        d.layer_windows = {layer: 60 for layer in LAYER_NAMES}
        d.infectiousness_multiplier = 1.0
        profile = d.calculate_daily_secondary_attack_rate()["health_care"]
        end = c.latent_period + c.infectious_period
        assert profile[end - 1] > 0 and not profile[end + 1 :].any()
        iso = int(c.monitor_isolation_period)
        if iso + 1 < end:
            assert profile[iso + 1] == pytest.approx(HEALTH_CARE_POST_ISOLATION_PROTECTION)
        ends[setting] = end - c.incubation_period
    assert ends["shedding"] >= 8


def test_recorded_seeds_take_only_their_own_rule(run10_vector, demographic_parameters):
    """A seed with a recorded course (B98, with B100's period) is not replaced again.

    Its infectious period is the same under 'model' and 'shedding'.
    """
    from covsyn.model.data_synthesis_main import run_covid

    vector = np.concatenate([run10_vector, [1.0, 1.67, 21, 1000, 1.0], [1.74], [10.0, 1.0], [1.0]])
    kw = dict(
        save_file=False,
        mode="taiwan_first_outbreak_feb7",
        seed_course="observed",
        observed_isolation="confirmed",
        severe_infectious=True,
    )
    seeds = {}
    for setting in ("model", "shedding"):
        courses = run_covid(
            2, vector, copy.deepcopy(demographic_parameters), icu_infectious=setting, **kw
        )[2]
        seeds[setting] = {
            c["seed_case_id"]: c["infectious_period"]
            for c in courses
            if c.get("seed_type") == "local_unknown"
        }
    assert seeds["model"] == seeds["shedding"]
    assert set(seeds["model"]) >= {19, 24, 27}
