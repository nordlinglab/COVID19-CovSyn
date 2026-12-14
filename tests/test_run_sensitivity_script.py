# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""scripts/run_sensitivity_tests.sh, with every CovSyn command replaced by a stub.

The stubs write the files each step reads, so the tests check the script's control flow: that
a rerun resumes a recalibration instead of starting a second one, and that a missing input stops
the run before any simulation that needs it.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_sensitivity_tests.sh"

UV_STUB = r"""#!/usr/bin/env bash
# Stub of `uv run <command> ...`: write what the real command would, log the call.
shift  # "run"
echo "$*" >> "$CALLS"
cmd=$1; shift
case $cmd in
  covsyn-sensitivity)
    sub=$1; shift
    case $sub in
      vector) mkdir -p "$2/param"; touch "$2/param/firefly_best.txt" ;;
      checklist) mkdir -p "$2"; echo '{"checks": []}' > "$2/checks.json" ;;
      config)
        mkdir -p "$(dirname "$2")"
        { grep -o 'production-[a-z0-9-]*' <<< "$*" | tail -1; cat "$1"; } > "$2" ;;
      *) echo "$sub output" ;;
    esac ;;
  covsyn-pipeline)
    if [ "$1" = --resume ]; then
      [ "${FAIL_RESUME:-}" = 1 ] && exit 1
      d=results/models/$2
    else
      [ "${FAIL_EARLY:-}" = 1 ] && exit 1
      id=$(date +%s%N)_$(head -1 "$2"); d=results/models/$id
      echo "[pipeline] run directory $PWD/$d"
      mkdir -p "$d/selected" "results/tables/$id"
      touch "$d/selected/firefly_best.txt"
      [ "${NO_TABLE:-}" = 1 ] || touch "results/tables/$id/age_rr_independent.json"
      [ "${FAIL_PIPELINE:-}" = 1 ] && exit 1
    fi
    echo "ALL DONE" > "$d/pipeline.log" ;;
  covsyn-closure-refit)
    [ "${FAIL_CLOSURE:-}" = 1 ] && exit 1
    mkdir -p "$1/r1_fit/param"; touch "$1/r1_fit/param/firefly_best.txt" ;;
  covsyn-health-care-refit) mkdir -p "$2/param"; touch "$2/param/firefly_best.txt" ;;
esac
"""


@pytest.fixture
def env(tmp_path):
    """Inputs laid out as on the Mac, stub uv and git on PATH, and a CovSyn root to run in."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(UV_STUB)
    (bin_dir / "git").write_text("#!/usr/bin/env bash\necho abc1234\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    for r in range(1, 6):
        for root in ("visit", "main"):
            p = tmp_path / root / f"r{r}_fit" / "param"
            p.mkdir(parents=True)
            (p / "firefly_best.txt").write_text("0 1 2\n")
        t = tmp_path / "vtables" / f"x_production-gplan-n24-a0p4-visit-r{r}"
        t.mkdir(parents=True)
        (t / "age_rr_independent.json").write_text("{}")
    m = tmp_path / "mtables" / "y_production-gplan-n24-a0p4-r1"
    m.mkdir(parents=True)
    (m / "age_rr_independent.json").write_text("{}")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "production-gplan-n24-a0p4-visit-r1.toml").write_text("")
    root = tmp_path / "covsyn"
    root.mkdir()
    return {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CALLS": str(tmp_path / "calls.txt"),
        "OUT": str(tmp_path / "out"),
        "VISIT_VECTORS": str(tmp_path / "visit"),
        "VISIT_TABLES": str(tmp_path / "vtables"),
        "VISIT_CONFIGS": str(tmp_path / "configs"),
        "MAIN_VECTORS": str(tmp_path / "main"),
        "MAIN_TABLES": str(tmp_path / "mtables"),
        "ROOT": str(root),
    }


def run(env, **extra):
    """Run the script in the CovSyn root; return its exit code."""
    return subprocess.run(
        ["bash", str(SCRIPT)], cwd=env["ROOT"], env={**env, **extra}, capture_output=True
    ).returncode


def calls(env, command):
    """The calls of one stubbed command."""
    lines = Path(env["CALLS"]).read_text().splitlines()
    return [c for c in lines if c.startswith(command)]


def test_a_full_run_reaches_the_end(env):
    """Every step runs once, and the log ends with the done marker."""
    assert run(env) == 0
    assert Path(env["OUT"], "run.log").read_text().splitlines()[-1].endswith("SENSITIVITY.ALL.DONE")
    assert len(calls(env, "covsyn-pipeline")) == 2


def test_a_rerun_after_a_failed_closure_refit_does_not_calibrate_again(env):
    """A finished calibration is reused; only the closure refit is repeated."""
    assert run(env, FAIL_CLOSURE="1") != 0
    assert run(env) == 0
    assert len(calls(env, "covsyn-pipeline")) == 2  # b109a once, b109a-hcomit once
    assert len(list(Path(env["ROOT"], "results", "models").iterdir())) == 2


def test_a_rerun_of_a_finished_run_starts_nothing(env):
    """A second invocation with the same OUT repeats no simulation and no calibration."""
    assert run(env) == 0
    before = len(Path(env["CALLS"]).read_text().splitlines())
    assert run(env) == 0
    after = Path(env["CALLS"]).read_text().splitlines()[before:]
    assert not [c for c in after if c.split()[:2] in (["covsyn-sensitivity", "checklist"],
                                                       ["covsyn-pipeline", "--config"])]


def test_a_missing_calibration_table_stops_before_its_checklists(env):
    """Without the recalibration's age risk ratio file, no checklist runs with an empty path."""
    assert run(env, NO_TABLE="1") != 0
    assert not Path(env["OUT"], "s293_C").exists()


def finished_run(env, name):
    """A finished calibration of the same name left in results/ by an earlier study."""
    run_id = f"1_production-gplan-n24-a0p4-{name}-r1"
    d = Path(env["ROOT"], "results", "models", run_id)
    (d / "selected").mkdir(parents=True)
    (d / "pipeline.log").write_text("ALL DONE\n")
    t = Path(env["ROOT"], "results", "tables", run_id)
    t.mkdir(parents=True)
    (t / "age_rr_independent.json").write_text("{}")


def test_an_earlier_run_of_the_same_name_is_neither_reused_nor_a_blocker(env):
    """A run this OUT did not start may come from another configuration; calibrate anew."""
    finished_run(env, "b109a")
    finished_run(env, "b109a-hcomit")
    assert run(env) == 0
    assert len([c for c in calls(env, "covsyn-pipeline --config")]) == 2
    assert not calls(env, "covsyn-pipeline --resume")


def test_an_interrupted_calibration_of_this_out_is_resumed(env):
    """The run this OUT started and did not finish is resumed, not started again."""
    assert run(env, FAIL_PIPELINE="1") != 0
    assert run(env) == 0
    assert len(calls(env, "covsyn-pipeline --config")) == 2  # b109a once, then b109a-hcomit
    assert len(calls(env, "covsyn-pipeline --resume")) == 1


def test_a_resume_that_fails_names_the_run_in_the_log(env):
    """A run that cannot be resumed is reported with its id."""
    assert run(env, FAIL_PIPELINE="1") != 0
    assert run(env, FAIL_RESUME="1") != 0
    log = Path(env["OUT"], "run.log").read_text()
    assert "could not resume" in log and "production-gplan-n24-a0p4-b109a-r1" in log


def test_a_changed_configuration_is_not_resumed(env, tmp_path):
    """A run started from another configuration is not continued as this step's result."""
    assert run(env, FAIL_PIPELINE="1") != 0
    Path(env["VISIT_CONFIGS"], "production-gplan-n24-a0p4-visit-r1.toml").write_text("changed")
    assert run(env) != 0
    assert "configuration changed" in Path(env["OUT"], "run.log").read_text()
    assert not calls(env, "covsyn-pipeline --resume")


def test_a_run_another_process_started_is_not_adopted(env):
    """After this OUT's pipeline failed before creating its run, a new foreign run is ignored."""
    assert run(env, FAIL_EARLY="1") != 0
    finished_run(env, "b109a")  # created by another process after the failed attempt
    assert run(env) == 0
    assert not calls(env, "covsyn-pipeline --resume")
    recorded = Path(Path(env["OUT"], "b109a", "run_dir.txt").read_text().strip())
    assert recorded.name != "1_production-gplan-n24-a0p4-b109a-r1"


def test_a_run_without_a_pinned_configuration_is_not_resumed(env):
    """A run begun by an earlier script version has no checksum; its configuration is unknown."""
    assert run(env, FAIL_PIPELINE="1") != 0
    Path(env["OUT"], "b109a", "config.sha256").unlink()
    assert run(env) != 0
    assert "earlier version" in Path(env["OUT"], "run.log").read_text()
    assert not calls(env, "covsyn-pipeline --resume")


def test_a_finished_run_without_a_pinned_configuration_is_not_reused(env):
    """A recorded run of an earlier script version is not refitted under an unknown config."""
    assert run(env, FAIL_CLOSURE="1") != 0
    Path(env["OUT"], "b109a", "config.sha256").unlink()
    assert run(env) != 0
    assert "earlier version" in Path(env["OUT"], "run.log").read_text()
    assert len(calls(env, "covsyn-closure-refit")) == 1


def test_a_done_recalibration_without_a_pinned_configuration_stops_the_run(env):
    """An earlier runner's DONE step is not reused under a configuration never compared."""
    assert run(env) == 0
    Path(env["OUT"], "b109a", "config.sha256").unlink()
    assert run(env) != 0
    assert "earlier version" in Path(env["OUT"], "run.log").read_text()


def test_a_recorded_run_this_step_did_not_start_stops_the_run(env):
    """run_dir.txt must name the run this step's own pipeline.log printed."""
    assert run(env, FAIL_CLOSURE="1") != 0
    finished_run(env, "b109a")
    foreign = Path(env["ROOT"], "results", "models", "1_production-gplan-n24-a0p4-b109a-r1")
    Path(env["OUT"], "b109a", "run_dir.txt").write_text(f"{foreign}\n")
    assert run(env) != 0
    assert "not started by" in Path(env["OUT"], "run.log").read_text()


def test_every_recalibration_stop_says_to_start_a_new_out(env):
    """Moving a step away leaves its DONE line and dependent results; only a new OUT is safe."""
    text = SCRIPT.read_text()
    stops = [line for line in text.splitlines() if 'note "FAILED $name' in line]
    assert stops and all("new OUT" in line or "did not finish" in line for line in stops)
    assert "move" not in text
