# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""covsyn-sensitivity: the commands of the health care and asymptomatic sensitivity tests."""

from __future__ import annotations

import json
import tomllib

import numpy as np
import pytest

from covsyn.validation import sensitivity as cli
from covsyn.validation import sensitivity_judge as sj

BASE_TOML = """# Task 10 production, run 1 of 5
[optimise]
mode = "production"
config_name = "production-gplan-n24-a0p4-visit-r1"
stream = 5
g_plan = 415

[revalidate]
stream = 203
"""


def test_config_renames_the_run_and_sets_the_revisit_rule(tmp_path):
    """B109 A recalibration: the base run's settings, another name, hospital_rules b109a."""
    base = tmp_path / "base.toml"
    base.write_text(BASE_TOML)
    out = tmp_path / "out.toml"
    cli.main(["config", str(base), str(out), "--name", "b109a-r1", "--hospital-rules", "b109a"])
    t = tomllib.loads(out.read_text())
    assert t["optimise"]["config_name"] == "b109a-r1"
    assert t["optimise"]["stream"] == 5 and t["revalidate"]["stream"] == 203
    assert t["model"]["hospital_rules"] == "b109a"
    assert "cheng_health_care_attack" not in t["optimise"]


def test_config_can_omit_the_cheng_health_care_attack_rates(tmp_path):
    """B112 option b: the objective without the Cheng health care attack-rate term."""
    base = tmp_path / "base.toml"
    base.write_text(BASE_TOML)
    out = tmp_path / "out.toml"
    cli.main(
        ["config", str(base), str(out), "--name", "b", "--hospital-rules", "b109a",
         "--omit-cheng-health-care-attack"]
    )
    assert tomllib.loads(out.read_text())["optimise"]["cheng_health_care_attack"] == "omitted"


def test_config_without_a_run_name_is_refused(tmp_path):
    """A base file without config_name cannot be renamed, so the run would keep its old name."""
    base = tmp_path / "base.toml"
    base.write_text("[optimise]\nstream = 5\n")
    with pytest.raises(SystemExit, match="config_name"):
        cli.main(["config", str(base), str(tmp_path / "o.toml"), "--name", "x"])


def test_vector_writes_the_variant_with_the_source_index_and_cost(tmp_path):
    """The vector command reads a firefly_best.txt and writes OUT/param/firefly_best.txt."""
    src = tmp_path / "firefly_best.txt"
    np.savetxt(src, np.concatenate([[0.0], np.full(212, 0.1), [9.0]])[None, :])
    cli.main(["vector", str(src), str(tmp_path / "run"), "attack-scale", "--scale", "4"])
    row = np.loadtxt(tmp_path / "run" / "param" / "firefly_best.txt", ndmin=2)[0]
    assert row.shape == (217,) and row[0] == 0.0 and row[-1] == 9.0
    assert np.allclose(row[1 + 145 : 1 + 170], 0.4) and row[-4:-1].tolist() == [1.0, 2.0, 0.0]


def test_vector_upper_bound_reads_the_search_box(tmp_path):
    """The upper bounds come from the initial population file's 'upper' array."""
    src = tmp_path / "firefly_best.txt"
    np.savetxt(src, np.concatenate([[0.0], np.full(212, 0.1), [9.0]])[None, :])
    box = tmp_path / "box.npz"
    np.savez(box, upper=np.full(212, 0.5), lower=np.zeros(212))
    cli.main(
        ["vector", str(src), str(tmp_path / "run"), "upper-bound", "--which", "contacts",
         "--box", str(box)]
    )
    row = np.loadtxt(tmp_path / "run" / "param" / "firefly_best.txt", ndmin=2)[0]
    assert row[1 + 21] == 0.5 and row[1 + 145] == 0.1


def write_checks(path, hc, fails=()):
    """A minimal checks.json."""
    items = [
        {"name": sj.HEALTH_CARE_INFECTIONS, "value": hc, "ok": True},
        {"name": sj.HEALTH_CARE_SAR, "value": 1.0, "ok": True},
        *[
            {"name": n, "value": 1.0, "ok": n not in fails}
            for n in (*sj.R_AND_K, *sj.EARLY_AND_LATE)
        ],
    ]
    path.write_text(json.dumps({"cases": 1, "checks": items}))


def test_judge_boost_prints_the_verdict(tmp_path, capsys):
    """The boost judge pairs the base and test files by position, one per run."""
    base, test = [], []
    for r in range(1, 6):
        b, t = tmp_path / f"b{r}.json", tmp_path / f"t{r}.json"
        write_checks(b, 0.03)
        write_checks(t, 0.07)
        base.append(str(b))
        test.append(str(t))
    cli.main(["judge", "boost", "--criterion", "floor", "--base", *base, "--test", *test])
    assert "ADOPTED" in capsys.readouterr().out


def test_judge_boost_refuses_unpaired_lists(tmp_path):
    """Five tests need five bases."""
    write_checks(tmp_path / "a.json", 0.07)
    with pytest.raises(SystemExit, match="pair"):
        cli.main(
            ["judge", "boost", "--criterion", "floor", "--base", str(tmp_path / "a.json"),
             "--test", str(tmp_path / "a.json"), str(tmp_path / "a.json")]
        )


def test_judge_rules_prints_each_rule(tmp_path, capsys):
    """The rules judge reads TEST MAIN UNADJUSTED."""
    for name, hc in (("t", 0.05), ("n", 0.03), ("a", 0.03)):
        write_checks(tmp_path / f"{name}.json", hc)
    cli.main(["judge", "rules", *(str(tmp_path / f"{n}.json") for n in "tna")])
    out = capsys.readouterr().out
    assert "rule1 False" in out and "NOT ADOPTED" in out


def test_checklist_runs_both_designs_then_the_checklist(tmp_path, monkeypatch):
    """checklist: 1,000 spread and 1,000 first-outbreak runs on one stream, then verify_phase_d."""
    calls = []
    monkeypatch.setattr(cli, "run", lambda cmd, env=None: calls.append((cmd, env)))
    cli.main(
        ["checklist", str(tmp_path / "param"), str(tmp_path / "out"), "--stream", "290",
         "--age-rr", "age.json", "--hospital-rules", "b109a"]
    )
    modes = [c[c.index("--mode") + 1] for c, _ in calls[:2]]
    assert modes == ["spread_Taiwan_weight", "taiwan_first_outbreak"]
    assert all("--stream" in c and c[c.index("--stream") + 1] == "290" for c, _ in calls[:2])
    assert all(c[c.index("--hospital-rules") + 1] == "b109a" for c, _ in calls[:2])
    assert calls[2][0][-1].endswith("checks.json") and calls[2][1]["AGE_RR_FILE"] == "age.json"


def test_checklist_skips_a_finished_run(tmp_path, monkeypatch):
    """A rerun resumes: an output with checks.json is not simulated again."""
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "checks.json").write_text("{}")
    calls = []
    monkeypatch.setattr(cli, "run", lambda cmd, env=None: calls.append(cmd))
    cli.main(["checklist", "p", str(tmp_path / "out"), "--stream", "1", "--age-rr", "a"])
    assert calls == []


def test_config_sets_hospital_rules_inside_an_existing_model_table(tmp_path):
    """A base with [model] (as default.toml has) must not get a second [model] table."""
    base = tmp_path / "base.toml"
    base.write_text(BASE_TOML + '\n[model]\nicu_infectious = "model"\nhospital_rules = "b103"\n')
    out = tmp_path / "out.toml"
    cli.main(["config", str(base), str(out), "--name", "x", "--hospital-rules", "b109a"])
    t = tomllib.loads(out.read_text())
    assert t["model"] == {"icu_infectious": "model", "hospital_rules": "b109a"}


def test_config_adds_hospital_rules_to_a_model_table_without_it(tmp_path):
    """An existing [model] without the key gets it."""
    base = tmp_path / "base.toml"
    base.write_text(BASE_TOML + '\n[model]\nicu_infectious = "model"\n')
    out = tmp_path / "out.toml"
    cli.main(["config", str(base), str(out), "--name", "x", "--hospital-rules", "b109a"])
    assert tomllib.loads(out.read_text())["model"]["hospital_rules"] == "b109a"


def test_config_omits_the_term_under_an_optimise_header_with_a_comment(tmp_path):
    """'[optimise]   # note' is still the optimise table."""
    base = tmp_path / "base.toml"
    base.write_text(BASE_TOML.replace("[optimise]", "[optimise]   # Task 10"))
    out = tmp_path / "out.toml"
    cli.main(["config", str(base), str(out), "--name", "x", "--omit-cheng-health-care-attack"])
    assert tomllib.loads(out.read_text())["optimise"]["cheng_health_care_attack"] == "omitted"


def test_config_replaces_an_existing_cheng_setting(tmp_path):
    """A base that already sets the term is changed, not given a duplicate key."""
    base = tmp_path / "base.toml"
    charged = 'stream = 5\ncheng_health_care_attack = "charged"'
    base.write_text(BASE_TOML.replace("stream = 5", charged))
    out = tmp_path / "out.toml"
    cli.main(["config", str(base), str(out), "--name", "x", "--omit-cheng-health-care-attack"])
    assert tomllib.loads(out.read_text())["optimise"]["cheng_health_care_attack"] == "omitted"


def test_config_without_an_optimise_table_cannot_omit_the_term(tmp_path):
    """Nothing to change must stop the run, not calibrate with the term still charged."""
    base = tmp_path / "base.toml"
    base.write_text('config_name = "a"\n')
    with pytest.raises(SystemExit, match="optimise"):
        cli.main(["config", str(base), str(tmp_path / "o.toml"), "--name", "x",
                  "--omit-cheng-health-care-attack"])
