# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""B112: the objective setting cheng_health_care_attack, option (b) of the B109 follow-up.

'charged' (the default) keeps the objective as it was. 'omitted' drops the health care group
from the Cheng 2020 day-binned per-contact attack-rate term, by zeroing that group's bin
weights, so the household and others groups score exactly as before and health care is held
by its infections per index case (B37), its contact counts, the B76 floor and the timing
shares. It reaches the optimiser and the revalidation, is recorded in config.json, and a
resumed or downstream command takes the record and refuses a conflicting flag (OpenAI review
of 2026-12-10 1215).
"""

import argparse
import json

import numpy as np
import pytest

from covsyn.calibration import cheng_attack_setting as cas

CONTACT = np.arange(18, dtype=float).reshape(3, 6) + 1.0
ATTACK = np.array(
    [[0.04, 0.051, 0.167, 0, 0, 0], [0.008, 0.02, 0.026, 0, 0, 0], [0, 0, 0.006, 0, 0, 0]]
)
WEIGHTS = np.array(
    [[1, 0.53, 0.15, 0.17, 0.12, 0.08], [1, 0.6, 0.3, 0.2, 0.1, 0.05], [1, 0.5, 0.4, 0.3, 0.2, 0.1]]
)


def _config(run_dir, settings):
    (run_dir / "config.json").write_text(json.dumps({"settings": settings}), encoding="utf-8")


def test_the_setting_has_two_values_and_defaults_to_charged():
    """The default leaves every existing run and command as it was."""
    assert cas.OPTIONS == ("charged", "omitted")
    assert cas.DEFAULT == "charged"


@pytest.mark.parametrize("bad", ["omit", "Omitted", "", None])
def test_an_unknown_setting_is_refused(bad):
    """Only the two names are accepted."""
    with pytest.raises(ValueError):
        cas.checked(bad)


def test_charged_returns_equal_copies():
    """The inputs come back unchanged, and changing the result leaves the inputs alone."""
    contact, attack, weights = cas.cheng_inputs(CONTACT, ATTACK, WEIGHTS, "charged")
    assert np.array_equal(contact, CONTACT) and np.array_equal(attack, ATTACK)
    assert np.array_equal(weights, WEIGHTS)
    weights[0, 0] = 99.0
    assert WEIGHTS[0, 0] == 1


def test_omitted_zeroes_only_the_health_care_weights():
    """Row 1 (CHENG_GROUPS' 'Health care') is zero; rows 0 and 2 and the inputs are unchanged."""
    from covsyn.calibration import fast_cost

    assert fast_cost.CHENG_GROUPS[cas.HEALTH_CARE_GROUP][0] == "Health care"
    before = WEIGHTS.copy()
    contact, attack, weights = cas.cheng_inputs(CONTACT, ATTACK, WEIGHTS, "omitted")
    assert np.all(weights[1] == 0)
    assert np.array_equal(weights[[0, 2]], WEIGHTS[[0, 2]])
    assert np.array_equal(contact, CONTACT) and np.array_equal(attack, ATTACK)
    assert np.array_equal(WEIGHTS, before)


@pytest.mark.parametrize("shape", [(2, 6), (3, 5), (18,), (0, 6)])
def test_weights_of_another_shape_are_refused(shape):
    """The weights must be the three Cheng groups of six bins each."""
    with pytest.raises(ValueError):
        cas.cheng_inputs(CONTACT, ATTACK, np.ones(shape), "omitted")


def test_the_cli_flag_is_given_only_off_the_default():
    """Default commands stay as they were."""
    assert cas.cli_args("charged") == []
    assert cas.cli_args("omitted") == ["--cheng-health-care-attack", "omitted"]
    with pytest.raises(ValueError):
        cas.cli_args("none")


def test_the_parser_leaves_the_flag_unset_unless_given():
    """Unset means the run's record decides."""
    parser = argparse.ArgumentParser()
    cas.add_argument(parser)
    assert parser.parse_args([]).cheng_health_care_attack is None
    parsed = parser.parse_args(["--cheng-health-care-attack", "omitted"])
    assert parsed.cheng_health_care_attack == "omitted"
    with pytest.raises(SystemExit):
        parser.parse_args(["--cheng-health-care-attack", "none"])


def test_the_recorded_setting_is_read_from_config_json(tmp_path):
    """A run records it; an older run without the key charged the group; none is unknown."""
    assert cas.recorded(tmp_path) is None
    _config(tmp_path, {})
    assert cas.recorded(tmp_path) == "charged"
    _config(tmp_path, {"cheng_health_care_attack": "omitted"})
    assert cas.recorded(tmp_path) == "omitted"
    _config(tmp_path, {"cheng_health_care_attack": "half"})
    with pytest.raises(ValueError):
        cas.recorded(tmp_path)


def test_a_command_takes_the_recorded_setting_and_refuses_a_conflict(tmp_path):
    """Without the flag the record decides; a flag that contradicts it is an error."""
    assert cas.resolve(None, tmp_path) == "charged"
    assert cas.resolve("omitted", tmp_path) == "omitted"
    _config(tmp_path, {"cheng_health_care_attack": "omitted"})
    assert cas.resolve(None, tmp_path) == "omitted"
    with pytest.raises(ValueError):
        cas.resolve("charged", tmp_path)
    _config(tmp_path, {})
    with pytest.raises(ValueError):
        cas.resolve("omitted", tmp_path)


def _attack_cost(monkeypatch, bins, setting):
    """fast_cost._cost's attack-rate part for pooled six-bin counts, the rest stubbed."""
    from covsyn.calibration import fast_cost
    from covsyn.calibration import firefly_optimizer as fo

    monkeypatch.setattr(fast_cost, "reduce_outcomes", lambda scalars: {"pre_onset_zero_share": 0.0})
    monkeypatch.setattr(fo, "outcome_penalty", lambda measured: 0.0)
    monkeypatch.setattr(fo, "physiology_penalty", lambda P: 0.0)
    monkeypatch.setattr(fo, "pre_onset_zero_probability", lambda P: 0.0)
    monkeypatch.setattr(fo, "reported_energy", lambda compute: float("nan"))
    cheng = cas.cheng_inputs(CONTACT, ATTACK, WEIGHTS, setting)
    _, parts = fast_cost._cost(np.zeros(212), ([], bins, [], 10), 10, np.zeros((1, 3)), *cheng)
    return parts["cost_attack_rate"]


def _bins(health_care_infections):
    bins = np.zeros((3, 2, 6))
    bins[:, 0] = 100.0
    bins[0, 1] = [5, 4, 10, 1, 0, 0]
    bins[2, 1] = [0, 1, 1, 0, 0, 0]
    bins[1, 1] = health_care_infections
    return bins


def test_omitted_makes_the_attack_term_blind_to_health_care_only(monkeypatch):
    """Omitted: health care infections do not move the term; household ones move both alike."""
    low, high = _bins([1, 2, 3, 0, 0, 0]), _bins([9, 8, 7, 5, 5, 2])
    charged = [_attack_cost(monkeypatch, b, "charged") for b in (low, high)]
    omitted = [_attack_cost(monkeypatch, b, "omitted") for b in (low, high)]
    assert charged[1] > charged[0]
    assert omitted[0] == pytest.approx(omitted[1])
    household = high.copy()
    household[0, 1, 0] += 20
    assert _attack_cost(monkeypatch, household, "charged") - charged[1] == pytest.approx(
        _attack_cost(monkeypatch, household, "omitted") - omitted[1]
    )


def test_omitted_with_a_matching_health_care_group_equals_charged(monkeypatch):
    """When health care matches Cheng exactly, its charged contribution is 0, so both agree."""
    bins = _bins(ATTACK[1] * 100.0)
    assert _attack_cost(monkeypatch, bins, "charged") == pytest.approx(
        _attack_cost(monkeypatch, bins, "omitted")
    )


@pytest.mark.parametrize(
    "module", ["covsyn.calibration.revalidation", "covsyn.calibration.firefly_optimizer"]
)
def test_both_objective_entry_points_accept_resolve_and_apply_the_setting(module):
    """The optimiser and the revalidation score candidates with the same objective."""
    import importlib
    import inspect

    source = inspect.getsource(importlib.import_module(module))
    for name in (
        "cheng_attack_setting.add_argument",
        "cheng_attack_setting.resolve",
        "cheng_attack_setting.cheng_inputs",
    ):
        assert name in source


def test_a_resume_refuses_the_flag(tmp_path):
    """A resumed run keeps the objective it started with; giving the flag is a mistake."""
    from covsyn.calibration import firefly_optimizer as fo

    args = argparse.Namespace(
        resume=tmp_path,
        run_dir=None,
        seed=None,
        mode=None,
        warm_start=None,
        cheng_health_care_attack="omitted",
    )
    with pytest.raises(SystemExit, match="--cheng-health-care-attack"):
        fo.resume_arguments(args)


def test_the_pipeline_takes_the_setting_and_refuses_an_unknown_value():
    """The [optimise] section takes it; its default is 'charged'."""
    from covsyn.pipeline import config as pconfig

    assert pconfig.PipelineConfig().cheng_health_care_attack == "charged"
    parsed = pconfig.parse('[optimise]\ncheng_health_care_attack = "omitted"\n', "p.toml")
    assert parsed.cheng_health_care_attack == "omitted"
    with pytest.raises(ValueError):
        pconfig.parse('[optimise]\ncheng_health_care_attack = "half"\n', "bad.toml")


def test_only_the_objective_stages_get_the_flag():
    """The optimiser and revalidation get it; the simulating stages do not.

    They take no such flag and keep their B101 and B109 flags only.
    """
    from covsyn.pipeline import config as pconfig
    from covsyn.pipeline import stages

    assert stages._objective_args(pconfig.PipelineConfig()) == []
    conf = pconfig.replace(pconfig.PipelineConfig(), cheng_health_care_attack="omitted")
    assert stages._objective_args(conf) == ["--cheng-health-care-attack", "omitted"]
    assert stages._model_args(conf) == []
