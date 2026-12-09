# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B109: the model setting hospital_rules lets a calibration run under B109 A.

'b103' (the default) simulates the vector as given; 'b109a' appends P[212..214] = (1, 2, 0)
(B104 weight 1, B109 revisits, B108 off) to a 212-long v2 vector before every simulation, so
the search box stays 212-long. It must reach the objective (fast_cost), the revalidation, the
checklist (data_synthesis_main, measure_age_rr) and be recorded; a downstream command without
the flag takes the run's recorded setting and refuses a conflicting one (OpenAI review of
2026-12-10 0750).
"""

import argparse
import json

import numpy as np
import pytest

from covsyn.model import scenario

TAIL = (1.0, 2.0, 0.0)


def test_the_setting_has_two_values_and_defaults_to_b103():
    """The default leaves every existing command and vector as it was."""
    assert scenario.HOSPITAL_RULES_OPTIONS == ("b103", "b109a")
    assert scenario.DEFAULT_HOSPITAL_RULES == "b103"


def test_b109a_appends_the_tail_to_a_212_long_vector():
    """The first 212 values stay, the tail is (1, 2, 0), and the input is not changed."""
    P = np.arange(212, dtype=float)
    out = scenario.with_hospital_rules(P, "b109a")
    assert out.shape == (215,)
    assert np.array_equal(out[:212], np.arange(212, dtype=float))
    assert tuple(out[212:]) == TAIL
    assert np.array_equal(P, np.arange(212, dtype=float))


@pytest.mark.parametrize("length", [0, 208, 211, 213, 215])
def test_b109a_refuses_any_other_length(length):
    """A v1 vector, or one that already has a tail, is refused rather than extended."""
    with pytest.raises(ValueError):
        scenario.with_hospital_rules(np.ones(length), "b109a")


@pytest.mark.parametrize("length", [208, 212, 215])
def test_b103_returns_the_vector_as_given(length):
    """Diagnostic runs that append their own tail keep working unchanged."""
    P = np.linspace(0, 1, length)
    assert np.array_equal(scenario.with_hospital_rules(P, "b103"), P)


@pytest.mark.parametrize("bad", ["b109", "B109A", "", None])
def test_an_unknown_setting_is_refused(bad):
    """Only the named settings exist."""
    with pytest.raises(ValueError):
        scenario.checked_hospital_rules(bad)
    with pytest.raises(ValueError):
        scenario.with_hospital_rules(np.ones(212), bad)


def test_the_cli_flag_is_given_only_off_the_default():
    """Commands of a default run stay as they were."""
    assert scenario.hospital_rules_cli_args("b103") == []
    assert scenario.hospital_rules_cli_args("b109a") == ["--hospital-rules", "b109a"]


def test_the_parser_leaves_the_flag_unset_unless_given():
    """None means 'take the run's recorded setting'."""
    parser = argparse.ArgumentParser()
    scenario.add_hospital_rules_argument(parser)
    assert parser.parse_args([]).hospital_rules is None
    assert parser.parse_args(["--hospital-rules", "b109a"]).hospital_rules == "b109a"
    with pytest.raises(SystemExit):
        parser.parse_args(["--hospital-rules", "b110"])


def _config(directory, settings):
    (directory / "config.json").write_text(json.dumps({"settings": settings}))


def test_the_recorded_setting_is_read_from_config_json(tmp_path):
    """A run records it; an older run without the key used B103; no config.json is unknown."""
    assert scenario.recorded_hospital_rules(tmp_path) is None
    _config(tmp_path, {})
    assert scenario.recorded_hospital_rules(tmp_path) == "b103"
    _config(tmp_path, {"hospital_rules": "b109a"})
    assert scenario.recorded_hospital_rules(tmp_path) == "b109a"
    _config(tmp_path, {"hospital_rules": "b110"})
    with pytest.raises(ValueError):
        scenario.recorded_hospital_rules(tmp_path)


def test_a_command_takes_the_recorded_setting_and_refuses_a_conflict(tmp_path):
    """Without the flag the record decides; a flag that contradicts it is an error."""
    assert scenario.resolve_hospital_rules(None, tmp_path) == "b103"
    assert scenario.resolve_hospital_rules("b109a", tmp_path) == "b109a"
    _config(tmp_path, {"hospital_rules": "b109a"})
    assert scenario.resolve_hospital_rules(None, tmp_path) == "b109a"
    assert scenario.resolve_hospital_rules("b109a", tmp_path) == "b109a"
    with pytest.raises(ValueError):
        scenario.resolve_hospital_rules("b103", tmp_path)
    _config(tmp_path, {})
    with pytest.raises(ValueError):
        scenario.resolve_hospital_rules("b109a", tmp_path)


@pytest.mark.parametrize(("setting", "length"), [("b103", 212), ("b109a", 215)])
def test_the_objective_workers_simulate_under_the_setting(monkeypatch, setting, length):
    """fast_cost's pool initialiser carries the setting into every simulation."""
    from covsyn.calibration import cheng_recording, fast_cost

    seen = []

    def fake(seed, P, demo, stage_times=None, **kw):
        seen.append(np.asarray(P).copy())
        raise RuntimeError("stop")

    monkeypatch.setattr(cheng_recording, "simulate", fake)
    fast_cost.init_worker({}, 3, hospital_rules=setting)
    try:
        with pytest.raises(RuntimeError):
            fast_cost._simulate([0], np.zeros(212), 3, fast_cost.timings.TaskClock(False, None))
    finally:
        fast_cost.init_worker({}, 3)
    assert len(seen[0]) == length
    assert fast_cost._WORKER_HOSPITAL_RULES == "b103"


def test_the_candidate_checklist_passes_the_setting_to_both_subprocesses(tmp_path, monkeypatch):
    """The checklist simulates under the same rules as the objective."""
    from covsyn.calibration import select_by_checklist as sbc

    calls = []
    monkeypatch.setattr(sbc, "_run", lambda args, log, env=None: calls.append(list(args)))
    try:
        sbc.evaluate_candidate(np.zeros(212), 0.0, tmp_path, {}, stream=301, hospital_rules="b109a")
    except Exception:  # noqa: BLE001 - the checklist output is not written by the fake
        pass
    simulating = [c for c in calls if "covsyn.validation.verify_phase_d" not in c]
    assert len(simulating) == 3
    assert all(c[-2:] == ["--hospital-rules", "b109a"] for c in simulating)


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
def test_every_entry_point_accepts_and_resolves_the_flag(module):
    """Each simulating command adds the flag and resolves it against the run's record."""
    import importlib
    import inspect

    source = inspect.getsource(importlib.import_module(module))
    assert "add_hospital_rules_argument" in source
    assert "hospital_rules" in source


def test_the_synthesis_reads_the_vector_under_the_resolved_setting(tmp_path):
    """data_synthesis_main's vector is the best row, extended under a recorded b109a."""
    from covsyn.model.data_synthesis_main import load_input_vector

    rows = np.vstack([np.r_[0, np.full(212, 0.5), 2.0], np.r_[1, np.full(212, 0.25), 1.0]])
    np.savetxt(tmp_path / "firefly_best.txt", rows)
    assert len(load_input_vector(tmp_path, None)) == 212
    _config(tmp_path, {"hospital_rules": "b109a"})
    P = load_input_vector(tmp_path, None)
    assert len(P) == 215 and P[0] == 0.25 and tuple(P[212:]) == TAIL
    with pytest.raises(ValueError):
        load_input_vector(tmp_path, "b103")


def test_the_age_risk_ratio_reads_the_vector_under_the_resolved_setting(tmp_path):
    """measure_age_rr extends the vector it simulates as data_synthesis_main does."""
    from covsyn.validation.measure_age_rr import load_vector

    rows = np.vstack([np.r_[0, np.full(212, 0.5), 2.0], np.r_[1, np.full(212, 0.25), 1.0]])
    np.savetxt(tmp_path / "firefly_best.txt", rows)
    assert len(load_vector(tmp_path, "b109a")) == 215
    _config(tmp_path, {"hospital_rules": "b109a"})
    assert len(load_vector(tmp_path, None)) == 215


def test_the_pipeline_passes_the_setting_to_every_simulating_stage():
    """The configuration takes the setting; its default is b103; an unknown value is refused."""
    from covsyn.pipeline import config as pconfig

    assert pconfig.PipelineConfig().hospital_rules == "b103"
    parsed = pconfig.parse('[model]\nhospital_rules = "b109a"\n', "p.toml")
    assert parsed.hospital_rules == "b109a"
    with pytest.raises(ValueError):
        pconfig.parse('[model]\nhospital_rules = "b110"\n', "bad.toml")


def test_the_stage_flags_carry_the_setting_only_off_the_default():
    """Every stage command gets the B101 and B109 flags from one place."""
    from covsyn.pipeline import config as pconfig
    from covsyn.pipeline import stages

    assert stages._model_args(pconfig.PipelineConfig()) == []
    conf = pconfig.replace(pconfig.PipelineConfig(), hospital_rules="b109a")
    assert stages._model_args(conf) == ["--hospital-rules", "b109a"]


def test_a_resume_refuses_the_flag(tmp_path):
    """A resumed run keeps the rules it started with; giving the flag is a mistake."""
    from covsyn.calibration import firefly_optimizer as fo

    args = argparse.Namespace(
        resume=tmp_path,
        run_dir=None,
        seed=None,
        mode=None,
        warm_start=None,
        hospital_rules="b109a",
    )
    with pytest.raises(SystemExit, match="--hospital-rules"):
        fo.resume_arguments(args)


def test_the_setting_discriminates_and_both_paths_match_a_manual_tail(demographic_parameters):
    """b109a changes the health care contacts of some index case, exactly as appending (1, 2, 0).

    The check can tell the two rules apart (some seed differs), so a path that dropped the
    setting would fail it.
    """
    from tests.test_hospital_ward_repeats import _index_case, _vector

    base = _vector([])
    differ = 0
    for seed in range(40):
        _, plain = _index_case(
            scenario.with_hospital_rules(base, "b103"), seed, demographic_parameters
        )
        _, rules = _index_case(
            scenario.with_hospital_rules(base, "b109a"), seed, demographic_parameters
        )
        _, manual = _index_case(_vector(list(TAIL)), seed, demographic_parameters)
        a = np.asarray(rules["health_care_contacts_matrix"])
        assert np.array_equal(a, np.asarray(manual["health_care_contacts_matrix"]))
        b = np.asarray(plain["health_care_contacts_matrix"])
        differ += int(a.shape != b.shape or not np.array_equal(a, b))
    assert differ > 0
