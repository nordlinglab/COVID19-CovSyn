# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Task 7, item 4: every use takes its seeds from its own stream.

Optimisation scores generation g on block g of its stream (1-99, default 1), the initial
population and generation 0 on block 0; revalidation scores block b of its validation stream
(200-299, default 200); the pipeline's synthesis chooses the candidate on stream 301 and
reports on stream 300 (decision of 2026-11-17: the report keeps E97's independent seeds). The
constants VALIDATION_SEED_START and --seed_start are replaced.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from covsyn.calibration import firefly_optimizer as fo
from covsyn.calibration import revalidation as rv
from covsyn.calibration import seed_streams as ss
from covsyn.model import data_synthesis_main as dsm
from covsyn.pipeline import config as pc
from tests import firefly_standins as standins
from tests.conftest import REPO_ROOT
from tests.test_task7_optimiser import started  # noqa: F401 (a fixture)

S = fo.SIMULATIONS_PER_EVALUATION


def test_a_generation_is_scored_on_its_block_of_its_stream():
    """Generation g: block g of the run's stream; the default stream is 1."""
    assert fo.generation_seed_offset(0) == ss.block_start(1, 0, S) == 10**7
    assert fo.generation_seed_offset(5, S, 7) == ss.block_start(7, 5, S)
    assert fo.generation_seed_offset(3, 3000) == ss.block_start(1, 3, 3000)


def test_a_run_scores_on_its_stream_and_records_it(tmp_path, monkeypatch):
    """Every candidate, the initial population's too, on the run's stream; config.json says so."""
    monkeypatch.setattr(fo, "result_path", tmp_path, raising=False)
    engine = fo.Firefly(pop_size=3, alpha_0=1, betamin=1, gamma=0.03, seed=2)
    engine.stream = 4
    engine.firefly(function=standins.recording, dim=208, lb=np.zeros(208), ub=np.ones(208),
                   demographic_parameters=None, max_generations=2, max_workers=2,
                   Cheng_contact_array=None, Cheng_attack_rate=None, norm_weights=None)  # fmt: skip
    for name, block in (("initial", 0), ("generation_0000", 0), ("generation_0001", 1)):
        with np.load(tmp_path / fo.CHECKPOINTS / f"{name}.npz") as saved:
            offsets = {p["scored_offset"] for p in json.loads(str(saved["cost_parts"]))}
        assert offsets == {ss.block_start(4, block, S)}, name
    assert json.loads((tmp_path / "config.json").read_text())["settings"]["stream"] == 4


def test_the_command_takes_the_stream(started):  # noqa: F811
    """--stream sets it; without it, stream 1."""
    assert started("--mode", "test")["engine"].stream == ss.DEFAULT_OPTIMISATION_STREAM


@pytest.mark.parametrize("stream", ["0", "100", "200", "x"])
def test_only_an_optimisation_stream_is_taken(monkeypatch, tmp_path, stream):
    """1 to 99: the others are reserved for monitoring, validation and reporting."""
    monkeypatch.setattr(sys, "argv", ["covsyn-optimise", "--stream", stream,
                                      "--run-dir", str(tmp_path / "r")])  # fmt: skip
    with pytest.raises(SystemExit):
        fo.main()
    assert not (tmp_path / "r").exists()


def test_revalidation_scores_blocks_of_its_validation_stream():
    """Block b of stream 200 by default, of another validation stream when given."""
    assert rv.validation_seed_blocks(3, S) == [ss.block_seeds(200, b, S) for b in range(3)]
    assert rv.validation_seed_blocks(2, S, 205) == [ss.block_seeds(205, b, S) for b in range(2)]
    assert not hasattr(rv, "VALIDATION_SEED_START")
    with pytest.raises(ValueError):
        rv.validation_seed_blocks(2, S, 1)  # an optimisation stream


def test_synthesis_takes_a_stream_not_a_seed_start():
    """Its Monte-Carlo seeds are block 0 of the stream, at the run's count."""
    parser_args = dsm.synthesis_seeds(301, 1000)
    assert parser_args == ss.block_seeds(301, 0, 1000)
    with pytest.raises(ValueError):
        dsm.synthesis_seeds(1, 1000)  # not a reporting or selection stream


def test_the_pipeline_streams():
    """Optimise on stream 1 and revalidate on 200 by default; the seed start is gone."""
    config = pc.load("default")
    assert (config.stream, config.validation_stream) == (1, 200)
    assert "independent_seed_start" not in {f.name for f in pc.dataclasses.fields(config)}
    with pytest.raises(ValueError, match="stream"):
        pc.parse("[synthesise]\nindependent_seed_start = 500000\n", "test.toml")
    for bad in ("[optimise]\nstream = 100\n", "[revalidate]\nstream = 1\n"):
        with pytest.raises(ValueError):
            pc.parse(bad, "test.toml")


@pytest.mark.parametrize("text", ["[synthesise]\nmonte_carlo = 10001\n",
                                  "[revalidate]\nblocks = 1001\n"])  # fmt: skip
def test_the_pipeline_refuses_more_than_a_stream_holds_at_once(text):
    """A block holds at most 10,000 seeds and a stream 1,000 blocks: said at startup.

    Not hours later, when the stage starts.
    """
    with pytest.raises(ValueError, match="at most"):
        pc.parse(text, "test.toml")


def test_a_profile_of_more_simulations_than_a_block_holds_is_refused(monkeypatch, tmp_path):
    """--simulations is S, at most 10,000 per block: refused before the run is claimed."""
    monkeypatch.setattr(sys, "argv", ["covsyn-optimise", "--mode", "profile", "--simulations",
                                      "10001", "--run-dir", str(tmp_path / "r")])  # fmt: skip
    with pytest.raises(SystemExit, match="10000|10,000"):
        fo.main()
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("text", ['[optimise]\nwarm_start = ["a.txt"]\n',
                                  "[synthesise]\nindependent_seed_start = 500000\n"])  # fmt: skip
def test_a_removed_setting_says_a_run_from_before_task_7_cannot_resume(text):
    """A new file is told to drop it; a saved run that sets it cannot be resumed.

    A saved pipeline.toml that still sets one belongs to a run started before Task 7.
    """
    with pytest.raises(ValueError, match="remove it") as error:
        pc.parse(text, "pipeline.toml")
    assert "pipeline.toml that sets it belongs to a run started before Task 7" in str(error.value)


def test_the_synthesis_modes_take_their_seeds_from_the_stream():
    """A pipeline mode takes block 0 of its stream, 301 when none is given, and says which."""
    assert dsm.seed_start_for("spread_Taiwan_weight", None, 1000) == (
        301, ss.block_start(301, 0, 1000))
    assert dsm.seed_start_for("cheng2020", 300, 1000) == (300, ss.block_start(300, 0, 1000))


@pytest.mark.parametrize("mode", ["test", "profile"])
def test_the_developer_modes_keep_their_seeds_and_refuse_a_stream(mode):
    """The test and profile modes run their own seeds from 0, so a stream is refused."""
    assert dsm.seed_start_for(mode, None, 20_000) == (None, None)
    with pytest.raises(ValueError, match="own seeds"):
        dsm.seed_start_for(mode, 300, 1000)


def test_the_selection_synthesis_names_its_stream(tmp_path, monkeypatch):
    """select_by_checklist chooses on stream 301, named, not left to the synthesis's default."""
    from covsyn.calibration import select_by_checklist as sel

    calls = []
    monkeypatch.setattr(sel, "_run", lambda args, log, env=None: calls.append(list(args)))
    with pytest.raises(FileNotFoundError):  # the checks.json it then reads was never written
        sel.evaluate_candidate(np.zeros(3), 1.0, tmp_path, {})
    syntheses = [a for a in calls if "covsyn.model.data_synthesis_main" in a]
    assert syntheses and all(a[a.index("--stream") + 1] == "301" for a in syntheses)
    ages = [a for a in calls if "covsyn.validation.measure_age_rr" in a]
    assert ages and all(a[a.index("--stream") + 1] == "301" for a in ages)


def test_the_age_risk_ratio_takes_its_seeds_from_a_stream():
    """The first n seeds of stream 301 by default, or of 300, split into the pool's batches."""
    from covsyn.validation import measure_age_rr as mar

    assert mar.parse_arguments(["run"]).stream == ss.SELECTION_STREAM
    batches = mar.seed_batches(300, 20_000, workers=4)
    assert [s for b in batches for s in b] == list(ss.first_seeds(300, 20_000))
    for stream in ("1", "200"):
        with pytest.raises(SystemExit):
            mar.parse_arguments(["run", "--stream", stream])


def test_the_pipeline_refuses_more_age_cases_than_a_stream_holds():
    """age_rr_cases seeds come from one stream, at most 10^7."""
    with pytest.raises(ValueError, match="at most"):
        pc.parse("[check]\nage_rr_cases = 10000001\n", "test.toml")


def test_stream_0_reproduces_the_earlier_seeds():
    """The regression pipeline re-makes output recorded on seeds 0.., stream 0 (Task 7)."""
    from covsyn.validation import measure_age_rr as mar

    assert dsm.seed_start_for("spread_Taiwan_weight", 0, 20) == (0, 0)
    assert mar.parse_arguments(["run", "400", "--stream", "0"]).stream == 0
    assert mar.seed_batches(0, 400, workers=4)[0][0] == 0


def test_the_regression_pipeline_runs_on_stream_0():
    """Its fixtures were recorded on seeds 0..; any other stream would change every file."""
    from tests import pipeline_runner

    steps = pipeline_runner.report_steps(REPO_ROOT)
    age = steps["measure_age_rr"]
    assert age[age.index("--stream") + 1] == "0"
    assert pipeline_runner.SYNTHESIS_STREAM == ["--stream", "0"]


def test_a_failed_age_risk_ratio_leaves_no_earlier_file_to_score(tmp_path):
    """A measurement that fails on a resumed check stage must not leave last attempt's file.

    The checklist scores B14 from the file when it exists, so a stale one would be reported.
    """
    from types import SimpleNamespace

    from covsyn.pipeline import stages

    stale = tmp_path / "age_rr_independent.json"
    stale.write_text('{"stale": true}')
    leftover = tmp_path / "age_rr_independent.json.k3j9x.tmp"  # a killed write's
    leftover.write_text("{")
    other = tmp_path / "age_rr.json.k3j9x.tmp"  # another measurement's, left alone
    other.write_text("{")
    calls = []

    def may(args, what, output):
        assert not stale.exists(), "the earlier file was still there as the measurement ran"
        assert not leftover.exists(), "a killed write's temporary file was left"
        calls.append(args)

    ctx = SimpleNamespace(layout=SimpleNamespace(tables=tmp_path), candidate=tmp_path / "c",
                          config=SimpleNamespace(age_rr_cases=20000), may=may)  # fmt: skip
    out = stages._age_rr(ctx, ss.REPORTING_STREAM, "age_rr_independent", "measure")
    assert out == stale and calls and not stale.exists()  # the measurement wrote nothing
    assert other.exists()


def test_a_leftover_that_cannot_be_removed_does_not_stop_the_measurement(tmp_path):
    """A directory named like a temporary file, say: warned about, and B14 still measured."""
    from types import SimpleNamespace

    from covsyn.pipeline import stages

    (tmp_path / "age_rr.json.k3j9x.tmp").mkdir()
    calls, warnings = [], []
    ctx = SimpleNamespace(layout=SimpleNamespace(tables=tmp_path), candidate=tmp_path / "c",
                          config=SimpleNamespace(age_rr_cases=20000), warnings=warnings,
                          may=lambda args, what, output: calls.append(args))  # fmt: skip
    stages._age_rr(ctx, ss.SELECTION_STREAM, "age_rr", "measure")
    assert calls and warnings and "age_rr.json.k3j9x.tmp" in warnings[0]


def test_an_earlier_measurement_that_cannot_be_removed_stops_the_stage(tmp_path):
    """Left in place it would be scored as this run's B14, so the stage stops, resumably."""
    from types import SimpleNamespace

    from covsyn.pipeline import stages

    (tmp_path / "age_rr.json").mkdir()  # cannot be unlinked as a file
    calls = []
    ctx = SimpleNamespace(layout=SimpleNamespace(tables=tmp_path), candidate=tmp_path / "c",
                          config=SimpleNamespace(age_rr_cases=20000), warnings=[],
                          may=lambda args, what, output: calls.append(args))  # fmt: skip
    with pytest.raises(stages.StageFailed, match="age_rr.json.*remove it by hand") as stop:
        stages._age_rr(ctx, ss.SELECTION_STREAM, "age_rr", "measure")
    assert stop.value.resumable and not calls


def test_a_checklist_can_be_validated_on_streams_290_to_299():
    """A candidate chosen on 301 is validated on seeds no choice saw (directed search, B96).

    Only the last ten validation streams take a synthesis and an age risk ratio; 200 to 289
    stay revalidation's, so stream 200 is still refused below.
    """
    from covsyn.validation import measure_age_rr as mar

    assert ss.CHECKLIST_VALIDATION_STREAMS == range(290, 300)
    for stream in (290, 299):
        assert dsm.synthesis_seeds(stream, 1000) == ss.block_seeds(stream, 0, 1000)
        assert mar.parse_arguments(["run", "--stream", str(stream)]).stream == stream
    for stream in (200, 289, 303):
        with pytest.raises((ValueError, SystemExit)):
            dsm.synthesis_seeds(stream, 1000)
        with pytest.raises(SystemExit):
            mar.parse_arguments(["run", "--stream", str(stream)])


def test_a_candidate_checklist_runs_on_the_stream_it_is_given(tmp_path, monkeypatch):
    """B96: the validation repeats the checklist on 298 and 299; 301 stays the default."""
    from covsyn.calibration import select_by_checklist as sel

    calls = []
    monkeypatch.setattr(sel, "_run", lambda args, log, env=None: calls.append(list(args)))
    with pytest.raises(FileNotFoundError):
        sel.evaluate_candidate(np.zeros(3), 1.0, tmp_path, {}, stream=298)
    streamed = [a for a in calls if "--stream" in a]
    assert len(streamed) == 3 and all(a[a.index("--stream") + 1] == "298" for a in streamed)
    with pytest.raises(ValueError):
        sel.evaluate_candidate(np.zeros(3), 1.0, tmp_path / "x", {}, stream=200)


@pytest.mark.parametrize("stream", [250, 251, 302])
def test_b97_streams_take_a_synthesis_an_age_rr_and_a_checklist(stream, tmp_path, monkeypatch):
    """B97: a full checklist on the search streams 250 and 251 and the selection stream 302."""
    from covsyn.calibration import select_by_checklist as sel
    from covsyn.validation import measure_age_rr as mar

    assert dsm.synthesis_seeds(stream, 1000) == ss.block_seeds(stream, 0, 1000)
    assert mar.parse_arguments(["run", "--stream", str(stream)]).stream == stream
    calls = []
    monkeypatch.setattr(sel, "_run", lambda args, log, env=None: calls.append(list(args)))
    with pytest.raises(FileNotFoundError):
        sel.evaluate_candidate(np.zeros(3), 1.0, tmp_path, {}, stream=stream)
    streamed = [a for a in calls if "--stream" in a]
    assert len(streamed) == 3 and all(a[a.index("--stream") + 1] == str(stream) for a in streamed)


@pytest.mark.parametrize("stream", [249, 252, 289, 303])
def test_other_streams_still_take_no_checklist(stream, tmp_path):
    """Only the streams B96 and B97 name are opened; their neighbours stay closed."""
    from covsyn.calibration import select_by_checklist as sel

    with pytest.raises((ValueError, SystemExit)):
        dsm.synthesis_seeds(stream, 1000)
    with pytest.raises(ValueError):
        sel.evaluate_candidate(np.zeros(3), 1.0, tmp_path, {}, stream=stream)
