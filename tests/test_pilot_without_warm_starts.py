# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""A pilot run can start without the warm starts, the fitted vectors of earlier runs.

Pilot 2 of 2026-11-23 (9792f7f) returned run 19, row 2 of the initial population, as the best
vector of 11 of its 12 runs: kept in the elite from generation 0, it was never beaten, so every
setting "agreed" and the rule compared nothing (user decision 2026-11-24: rerun without it).
--without-warm-starts takes the literature vector and then the Latin hypercube rows, leaving out
rows 1 to len(WARM_STARTS); a choice of the pilot mode, while production always leaves them out
(user decision 2026-11-24: its result is to be the calibration's own).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from covsyn.calibration import firefly_optimizer as fo
from covsyn.calibration import initial_population as ip
from covsyn.calibration import monitoring, parameter_space
from tests.test_task7_optimiser import POPULATION, started  # noqa: F401 (a fixture)

PILOT = ("--mode", "pilot", "--pop-size", "24", "--generations", "415", "--simulations", "3000",
         "--alpha-0", "0.2")  # fmt: skip


def _space():
    space = parameter_space.load()
    return space.lower, space.upper


def test_without_warm_starts_the_rows_are_the_literature_then_the_hypercube():
    """Row 0, then rows 1 + len(WARM_STARTS) onwards."""
    lower, upper = _space()
    rows = ip.load(ip.population_path(ip.CURRENT_VERSION), 24, lower, upper, without_warm_starts=True)
    with np.load(ip.population_path(ip.CURRENT_VERSION)) as saved:
        everything = saved["normalized"]
    skip = 1 + len(ip.WARM_STARTS)
    np.testing.assert_array_equal(rows, np.vstack([everything[:1], everything[skip:skip + 23]]))


def test_with_warm_starts_the_rows_are_unchanged():
    """The default still takes the first n rows."""
    lower, upper = _space()
    with np.load(ip.population_path(ip.CURRENT_VERSION)) as saved:
        first = saved["normalized"][:24]
    np.testing.assert_array_equal(ip.load(ip.population_path(ip.CURRENT_VERSION), 24, lower, upper), first)


def test_without_warm_starts_fewer_fireflies_fit():
    """N_MAX - len(WARM_STARTS) rows are left; one more is refused."""
    lower, upper = _space()
    most = ip.N_MAX - len(ip.WARM_STARTS)
    assert len(ip.load(ip.population_path(ip.CURRENT_VERSION), most, lower, upper, without_warm_starts=True)) == most
    with pytest.raises(ip.RunSizeOutOfRange, match="without the warm starts"):
        ip.load(ip.population_path(ip.CURRENT_VERSION), most + 1, lower, upper, without_warm_starts=True)


def test_a_pilot_run_can_start_without_the_warm_starts(started):  # noqa: F811
    """The optimiser takes those rows and records that it left the warm starts out."""
    seen = started(*PILOT, "--without-warm-starts")
    lower, upper = _space()
    want = ip.load(POPULATION, 24, lower, upper, without_warm_starts=True)
    np.testing.assert_array_equal(seen["initial_population"], want)
    assert seen["engine"].run_settings["initial_population"]["without_warm_starts"] is True


def test_a_pilot_run_records_that_it_kept_them(started):  # noqa: F811
    """The default is recorded too, so every config.json says which rows the run took."""
    seen = started(*PILOT)
    assert seen["engine"].run_settings["initial_population"]["without_warm_starts"] is False


@pytest.mark.parametrize("mode", ["train", "production"])
def test_leaving_the_warm_starts_out_is_for_the_pilot_only(monkeypatch, tmp_path, mode):
    """Refused in any other mode, before a run directory is claimed.

    Production always leaves them out, the other modes keep them.
    """
    monkeypatch.setattr(sys, "argv", ["covsyn-optimise", "--mode", mode, "--without-warm-starts",
                                      "--run-dir", str(tmp_path / "r")])  # fmt: skip
    with pytest.raises(SystemExit, match="--without-warm-starts"):
        fo.main()
    assert not (tmp_path / "r").exists()


def test_a_resume_refuses_the_flag(monkeypatch, tmp_path):
    """A resumed run keeps the rows it started with."""
    monkeypatch.setattr(sys, "argv", ["covsyn-optimise", "--resume", str(tmp_path),
                                      "--without-warm-starts"])  # fmt: skip
    with pytest.raises(SystemExit, match="--without-warm-starts"):
        fo.main()


def test_the_rows_left_out_are_the_file_s_own_warm_starts(tmp_path, monkeypatch):
    """A file made with one warm start drops one row, whatever WARM_STARTS says now."""
    lower, upper = _space()
    with np.load(ip.population_path(ip.CURRENT_VERSION)) as saved:
        rows = saved["normalized"]
    path = tmp_path / "initial_population_v9.npz"
    np.savez(path, normalized=rows, lower=lower, upper=upper, warm_starts=np.array(["a.txt"]),
             sha256=np.array(ip.digest(rows, lower, upper)), version=np.array(9))  # fmt: skip
    monkeypatch.setattr(ip, "WARM_STARTS", ("a.txt", "b.txt", "c.txt"))
    got = ip.load(path, 5, lower, upper, without_warm_starts=True)
    np.testing.assert_array_equal(got, np.vstack([rows[:1], rows[2:6]]))


def test_production_always_starts_without_the_warm_starts(started):  # noqa: F811
    """User decision 2026-11-24: production runs as the rerun pilot did, without them."""
    from tests.test_task9_production import PRODUCTION

    seen = started(*PRODUCTION)
    lower, upper = _space()
    want = ip.load(POPULATION, 48, lower, upper, without_warm_starts=True)
    np.testing.assert_array_equal(seen["initial_population"], want)
    assert seen["engine"].run_settings["initial_population"]["without_warm_starts"] is True


def _production_run(path, population, **settings):
    """A production run's directory with a checkpoint, its config.json naming its population.

    settings: more of config.json's settings; by default the stopping rule of 2026-11-26.
    """
    import json

    from tests.test_task4_resume import RESUMABLE

    recorded = {"mode": "production", "pop_size": 4, "max_generations": 1000, "simulations": 300,
                "pilot": "20261201-000000_abcdef0_pilot-size", **RESUMABLE,
                "initial_population": population,
                "stop_rule": monitoring.STOP_RULE, **settings}  # fmt: skip
    recorded = {key: value for key, value in recorded.items() if value is not None}
    (path / "config.json").write_text(json.dumps({"rng_seed": 1, "settings": recorded}))
    (path / "checkpoints").mkdir()
    (path / "checkpoints" / "initial.npz").write_text("x")
    lower, upper = _space()
    np.savetxt(path / "bound.txt", np.vstack((lower, upper)))
    return path


@pytest.mark.parametrize("population", [{"version": 1, "sha256": "x"},
                                        {"version": 1, "sha256": "x",
                                         "without_warm_starts": False}])  # fmt: skip
def test_a_production_run_begun_with_the_warm_starts_does_not_resume(
    monkeypatch, tmp_path, capsys, population
):
    """Code review round 6: its result would not be the calibration's own."""
    from covsyn.runtime import runs

    monkeypatch.setattr(sys, "argv", ["covsyn-optimise", "--resume",
                                      str(_production_run(tmp_path, population))])  # fmt: skip
    with pytest.raises(SystemExit) as stop:
        fo.main()
    assert stop.value.code == runs.NOT_RESUMABLE
    assert "warm starts" in capsys.readouterr().err


def test_a_production_run_begun_without_them_resumes(monkeypatch, tmp_path):
    """Recorded without the warm starts: the resume goes on."""
    from tests.test_task9_pilot_mode import _resume

    run = _production_run(tmp_path, {"version": 1, "sha256": "x", "without_warm_starts": True})
    seen = _resume(monkeypatch, run)
    assert seen["engine"].pop_size == 4


def test_the_population_module_loads_no_scipy():
    """The pilot's design check reads it; only building a population needs scipy."""
    import subprocess

    code = ("import sys; import covsyn.calibration.initial_population; "
            "print('scipy' in sys.modules)")  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def _complete(path, normalized):
    """A complete population but for its rows (code review round 20)."""
    np.savez(path, normalized=normalized, lower=np.zeros(2), upper=np.ones(2),
             sha256=np.array("x"), warm_starts=np.array(["a"]), version=np.array(1))
    return path.read_bytes()


def _zero_d(path):
    return _complete(path, np.float64(1.0))


def _unknown_compression(path):
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        z.writestr("normalized.npy", b"x")
    raw = bytearray(path.read_bytes())
    for header in (b"PK\x03\x04", b"PK\x01\x02"):  # method 99 in both headers
        at = raw.find(header)
        offset = 8 if header == b"PK\x03\x04" else 10
        raw[at + offset:at + offset + 2] = (99).to_bytes(2, "little")
    return bytes(raw)


def _corrupt_deflate(path):
    np.savez_compressed(path, normalized=np.arange(4000.0).reshape(40, 100),
                        warm_starts=np.array(["a"]), sha256=np.array("x"),
             version=np.array(1))  # fmt: skip
    raw = bytearray(path.read_bytes())
    for i in range(200, 240):
        raw[i] ^= 0xFF
    return bytes(raw)


def _an_npy(path):
    with open(path, "wb") as f:  # one array, not an archive of them (code review round 12)
        np.save(f, np.zeros(3))
    return path.read_bytes()


def _one_d(path):
    return _complete(path, np.zeros(9))  # round 14


@pytest.mark.parametrize("content", [b"", b"PK\x03\x04 truncated", _zero_d, _unknown_compression,
                                     _corrupt_deflate, _an_npy, _one_d])  # fmt: skip
def test_every_read_failure_is_one_exception(tmp_path, content):
    """Any failure reading the file is PopulationUnreadable, which callers catch alone."""
    path = tmp_path / "initial_population_v1.npz"
    path.write_bytes(content if isinstance(content, bytes) else content(path))
    with pytest.raises(ip.PopulationUnreadable):
        ip.rows_available(path, True)


@pytest.mark.parametrize("content", [_zero_d, _one_d])
def test_rows_that_are_not_2_d_are_refused_for_that_reason(tmp_path, content):
    """Their own check refuses them, not a missing array (code review round 20)."""
    path = tmp_path / "initial_population_v1.npz"
    content(path)
    with pytest.raises(ip.PopulationUnreadable, match="not a non-empty 2-D array"):
        ip.rows_available(path, True)


def test_a_missing_file_is_unreadable_too(tmp_path):
    """Missing is one of the ways a file cannot be read."""
    with pytest.raises(ip.PopulationUnreadable):
        ip.rows_available(tmp_path / "absent.npz")


def test_a_wrong_call_is_not_taken_for_an_unreadable_file(tmp_path):
    """A programming error at the call raises as itself (code review round 10)."""
    with pytest.raises(TypeError):
        ip.rows_available(tmp_path / "absent.npz", True, "extra")


@pytest.mark.parametrize("path", [None, 3])
def test_a_path_of_the_wrong_type_is_a_programming_error(path):
    """Not a file that cannot be read (code review round 11)."""
    with pytest.raises(TypeError):
        ip.rows_available(path)


def test_a_bug_in_the_body_is_not_taken_for_an_unreadable_file(tmp_path, monkeypatch):
    """A failure outside reading and decoding raises as itself."""
    path = tmp_path / "p.npz"
    np.savez(path, normalized=np.zeros((5, 2)), lower=np.zeros(2), upper=np.ones(2),
             warm_starts=np.array(["a"]), sha256=np.array("x"),
             version=np.array(1))  # fmt: skip
    def fail_on_array(value):
        if isinstance(value, np.ndarray):
            raise ZeroDivisionError("unexpected failure after decoding")
        return len(value)

    monkeypatch.setattr(ip, "len", fail_on_array, raising=False)
    with pytest.raises(ZeroDivisionError):
        ip.rows_available(path)


def test_the_message_names_the_file_once(tmp_path):
    """The OS error repeats the path; the message gives it once (code review round 11)."""
    path = tmp_path / "absent.npz"
    with pytest.raises(ip.PopulationUnreadable) as unreadable:
        ip.rows_available(path)
    assert str(unreadable.value).count(str(path)) == 1
    assert "No such file" in str(unreadable.value)


@pytest.mark.parametrize(("rows", "warm_count", "left"), [(1, 0, 1), (6, 5, 1), (9, 5, 4)])
def test_the_count_is_the_rows_load_keeps(tmp_path, rows, warm_count, left):
    """One row is reserved for the literature vector, even at either valid boundary."""
    path = tmp_path / "p.npz"
    np.savez(path, normalized=np.zeros((rows, 2)), lower=np.zeros(2), upper=np.ones(2),
             warm_starts=np.array(list("abcde"[:warm_count]), dtype=str),
             sha256=np.array("x"), version=np.array(1))  # fmt: skip
    assert ip.rows_available(path, True) == left


def test_a_bytes_path_is_read(tmp_path):
    """np.load takes a bytes path, so the check does too (code review round 12)."""
    path = tmp_path / "p.npz"
    np.savez(path, normalized=np.zeros((5, 2)), lower=np.zeros(2), upper=np.ones(2),
             warm_starts=np.array(["a"]), sha256=np.array("x"),
             version=np.array(1))  # fmt: skip
    assert ip.rows_available(os.fsencode(path)) == 5


def test_a_bytes_path_is_named_as_text(tmp_path):
    """Not as b'...' in the message the user reads (code review round 13)."""
    path = tmp_path / "absent.npz"
    with pytest.raises(ip.PopulationUnreadable) as unreadable:
        ip.rows_available(os.fsencode(path))
    assert str(unreadable.value).startswith(f"{path} cannot be read")
