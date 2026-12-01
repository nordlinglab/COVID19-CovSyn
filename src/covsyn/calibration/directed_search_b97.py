# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
r"""B96's failure followed by a small re-search, by rules fixed before it ran (B97).

The search starts from one frozen vector, S97, and screens on streams 250 and 251. It runs
the full checklist on a frozen shortlist on the same two streams, chooses on stream 302 and
validates the locked vector next to B96's on streams 296 and 297. A checklist is judged on
46 items; the 8 that depend only on the stream are reported apart. docs/covsyn_decisions.md
B97 is the specification. Its result supplements the main run and B96; it replaces neither.

Usage (repository root):
    uv run python -m covsyn.calibration.directed_search_b97 OUT_DIR --start S97.txt \\
        --b96 B96_CHOSEN.txt RUN_DIR...

RUN_DIR holds selected/firefly_best.txt; the ten Task 10 runs are the interpolation donors.
Each phase writes its result to OUT_DIR and a line to OUT_DIR/run.log; a rerun skips the
phases already written, so a stopped search resumes at the phase it was in.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from covsyn.calibration import fast_cost, parameter_space, seed_streams
from covsyn.calibration import firefly_optimizer as fo
from covsyn.calibration.directed_search import perturb, selected_vector
from covsyn.calibration.select_by_checklist import evaluate_candidate

# The rules B97 fixed before the search ran.
S97_SHA256 = "da47e4b97e20e7c1d6416bc338440958d7cb8ab20fc8201680bccc3831c33dea"
SEARCH_STREAMS = seed_streams.SEARCH_CHECKLIST_STREAMS
CHOICE_STREAM = seed_streams.DIRECTED_SELECTION_STREAM
REPORT_STREAM = seed_streams.SELECTION_STREAM  # 301: computed only after the lock
VALIDATION_STREAMS = (296, 297)
SIMULATIONS = 3000
BUDGET = 300
RNG_SEED = 97
P40 = 40
P40_RANGE = (1.70, 1.80)
P40_PROBABILITY = 0.2
INTERPOLATE_PROBABILITY = 0.2
INTERPOLATE_MAX = 0.5
SIGMA = 0.03
HOUSEHOLD = list(range(0, 7))
WORKPLACE = list(range(14, 21))
COMMUNITY = list(range(28, 35))
PERTURBED_BLOCKS = (HOUSEHOLD, WORKPLACE, COMMUNITY)
LAYERS = ("household", "school", "workplace", "health_care", "municipality")
TEMPLATE_START = 70
TEMPLATE_LENGTH = 25
NO_INFECTIONS = 1e-9
SHORTLISTED = 5
CHOSEN_IMPROVEMENTS = 2
# The checks that depend only on the stream (B97): the index cases' demographic and social draws
# come right after np.random.seed, before any draw that depends on the parameters.
INPUT_CHECKS = (
    "household: other members per case",
    "household: living alone",
    "class size, elementary (7-12)",
    "class size, junior high (13-15)",
    "class size, senior high (16-18)",
    "class size, university (19-22)",
    "cases with candidate contacts but no effective-contact record",
    "measured age risk ratio, 20-39",
)

Key = tuple


def _combine(per_stream: Sequence[tuple[int, float]], cost: float) -> Key:
    """Each maximum on its own, then the sums, then the cost (B97)."""
    if not per_stream:
        raise ValueError("a B97 key needs the per-stream results")
    misses = [m for m, _ in per_stream]
    sizes = [s for _, s in per_stream]
    return (max(misses), sum(misses), max(sizes), sum(sizes), float(cost))


def screening_key(per_stream: Sequence[tuple[dict, float]], targets: dict, scale: Callable) -> Key:
    """The charged targets' misses and normalised sizes over the search streams.

    Args:
        per_stream: (measured, total cost) for each search stream.
        targets: name -> (lower, upper, weight); only weight > 0 counts.
        scale: (name, lower, upper) -> the unit a miss is divided by.

    Returns:
        (worst misses, total misses, worst size, total size, mean cost). A measure that is
        missing or not finite is a miss of size 1.
    """
    if not per_stream:
        raise ValueError("a B97 key needs the per-stream results")
    rows = []
    for measured, _ in per_stream:
        misses, size = 0, 0.0
        for name, (lo, hi, weight) in targets.items():
            if weight <= 0:
                continue
            x = measured.get(name, np.nan)
            if x is None or not np.isfinite(x):
                misses, size = misses + 1, size + 1.0
                continue
            miss = max(0.0, lo - x, x - hi)
            if miss > 0:
                misses, size = misses + 1, size + miss / (scale(name, lo, hi) or 1.0)
        rows.append((misses, size))
    return _combine(rows, float(np.mean([cost for _, cost in per_stream])))


def checklist_misses(checks: list[dict]) -> tuple[int, float]:
    """The 46 judged items strictly outside their target (ok~ included) and their size.

    The value must lie inside the band, ends included. A miss is divided by the band width, or
    by |finite end| of a one-sided band (1 when that end is 0); a value that is missing or not
    finite is a miss of size 1.
    """
    misses, size = 0, 0.0
    for c in checks:
        if c.get("ok") is None or c.get("target") is None or c.get("name") in INPUT_CHECKS:
            continue
        lo, hi = c["target"]
        x = c.get("value")
        if x is None or not np.isfinite(x):
            misses, size = misses + 1, size + 1.0
            continue
        miss = max(0.0, (lo - x) if lo is not None else 0.0, (x - hi) if hi is not None else 0.0)
        if miss > 0:
            if lo is not None and hi is not None and hi > lo:
                unit = hi - lo
            else:
                unit = abs(lo if lo is not None else hi) or 1.0
            misses, size = misses + 1, size + miss / unit
    return misses, size


def checklist_key(per_stream: Sequence[list[dict]], cost: float) -> Key:
    """The 46-item key over the search streams; cost is the screening mean cost."""
    return _combine([checklist_misses(checks) for checks in per_stream], cost)


def improves(key: Key, base: Key) -> bool:
    """B97: the worst stream no worse and at least one miss fewer in total than S97."""
    return key[0] <= base[0] and key[1] <= base[1] - 1


def compensate(P, base_ipi, new_ipi, lower, upper) -> np.ndarray:
    """One compensation round: each layer's template times the mean of base / new.

    Args:
        P: The vector after the P[40] draw.
        base_ipi: S97's infections per index by layer, one dict per search stream.
        new_ipi: P's infections per index by layer, one dict per search stream.
        lower: The parameters' lower bounds.
        upper: The parameters' upper bounds.

    Returns:
        P with each layer's template P[70 + 25 l : 95 + 25 l] scaled and clipped; a layer
        with no infections on any stream is left alone.
    """
    moved = np.asarray(P, float).copy()
    for i, layer in enumerate(LAYERS):
        new = [n[layer] for n in new_ipi]
        if min(new) <= NO_INFECTIONS:
            continue
        factor = float(np.mean([b[layer] / n for b, n in zip(base_ipi, new, strict=True)]))
        block = slice(
            TEMPLATE_START + TEMPLATE_LENGTH * i, TEMPLATE_START + TEMPLATE_LENGTH * (i + 1)
        )
        moved[block] = np.clip(moved[block] * factor, lower[block], upper[block])
    return moved


def interpolate(P, donor, t, lower, upper) -> np.ndarray:
    """The workplace block moved a fraction t of the way to the donor's, clipped."""
    moved = np.asarray(P, float).copy()
    moved[WORKPLACE] = np.clip(
        P[WORKPLACE] + t * (donor[WORKPLACE] - P[WORKPLACE]), lower[WORKPLACE], upper[WORKPLACE]
    )
    return moved


def _restore_fixed(moved, P, lower, upper) -> np.ndarray:
    """Fixed parameters and P[35] keep their values in every move (B97)."""
    keep = lower == upper
    keep[35] = True
    moved[keep] = P[keep]
    return moved


def propose(P, donors, lower, upper, rng, remaining) -> tuple[str, np.ndarray]:
    """Draw one move; the P[40] move is redrawn when fewer than two evaluations remain.

    The P[40] move returns the vector before compensation; the search compensates it.
    """
    p40, interp = P40_PROBABILITY, INTERPOLATE_PROBABILITY
    if remaining < 2:
        p40, interp = 0.0, INTERPOLATE_PROBABILITY / (1 - P40_PROBABILITY)
    u = rng.random()
    if u < p40:
        moved = np.asarray(P, float).copy()
        moved[P40] = rng.uniform(*P40_RANGE)
        kind = "p40"
    elif u < p40 + interp:
        donor = donors[int(rng.integers(len(donors)))]
        t = rng.uniform(0.0, INTERPOLATE_MAX)
        moved, kind = interpolate(P, donor, t, lower, upper), "interpolate"
    else:
        block = PERTURBED_BLOCKS[int(rng.integers(len(PERTURBED_BLOCKS)))]
        moved, kind = perturb(P, block, lower, upper, rng, sigma=SIGMA), "perturb"
    return kind, _restore_fixed(moved, np.asarray(P, float), lower, upper)


def search(start, evaluate, donors, lower, upper, budget, rng) -> dict:
    """Moves from start, kept only when the key is strictly lower, until the budget is spent.

    Args:
        start: S97.
        evaluate: P -> (key, infections per index by layer for each search stream); one call
            is one evaluation of the budget.
        donors: The interpolation donors.
        lower: The parameters' lower bounds.
        upper: The parameters' upper bounds.
        budget: Evaluations; S97's own is not counted.
        rng: The search's random generator (seed 97).

    Returns:
        start_key, the accepted vectors with their keys in order, and one record per move.
    """
    if not donors:
        raise ValueError("the search needs at least one interpolation donor")
    start = np.asarray(start, float)
    start_key, base_ipi = evaluate(start)
    best, key = start.copy(), start_key
    accepted, history, spent = [], [], 0
    while spent < budget:
        kind, moved = propose(best, donors, lower, upper, rng, budget - spent)
        if kind == "p40":
            _, new_ipi = evaluate(moved)
            moved = compensate(moved, base_ipi, new_ipi, lower, upper)
            spent += 1
        new, _ = evaluate(moved)
        spent += 1
        ok = new < key
        history.append(
            {"move": len(history), "kind": kind, "key": new, "previous": key, "accepted": ok}
        )
        if ok:
            best, key = moved, new
            accepted.append({"vector": moved.tolist(), "key": new})
    return {"start_key": start_key, "accepted": accepted, "history": history}


def shortlist(start, accepted) -> list[np.ndarray]:
    """S97 and the best distinct accepted vectors, at most SHORTLISTED of them.

    Ties keep the order of acceptance; a vector equal to S97 or to an earlier one is dropped.
    """
    start = np.asarray(start, float)
    seen = {start.tobytes()}
    chosen = [start]
    order = sorted(range(len(accepted)), key=lambda i: tuple(accepted[i]["key"]))
    for i in order:
        v = np.asarray(accepted[i]["vector"], float)
        if v.tobytes() in seen:
            continue
        seen.add(v.tobytes())
        chosen.append(v)
        if len(chosen) > SHORTLISTED:
            break
    return chosen


def choice_list(rows: list[dict]) -> list[int]:
    """The vectors that go to 302: S97 (index 0) and up to two improvements, best first.

    Empty when no candidate improves on S97, which is then locked without running 302.
    """
    base = next(r["key"] for r in rows if r["index"] == 0)
    better = [r for r in rows if r["index"] != 0 and improves(r["key"], base)]
    better.sort(key=lambda r: (tuple(r["key"]), r["index"]))
    if not better:
        return []
    return [0] + [r["index"] for r in better[:CHOSEN_IMPROVEMENTS]]


def choose(rows: list[dict]) -> int:
    """302's choice: misses, size, screening cost, then S97 (index 0) first."""
    return min(rows, key=lambda r: (r["misses"], r["size"], r["cost"], r["index"] != 0))["index"]


# ---------------------------------------------------------------------- running it


def _log(out: Path, line: str) -> None:
    with open(out / "run.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluator(pool, demo, cheng) -> Callable:
    """P -> (screening key, infections per index by layer per stream), with the mean cost."""
    offsets = [seed_streams.block_start(s, 0, SIMULATIONS) for s in SEARCH_STREAMS]

    def evaluate(P):
        per_stream, ipi = [], []
        for offset in offsets:
            cost = fast_cost.cost_function(
                P, demo, pool, *cheng, seed_offset=offset, simulations=SIMULATIONS
            )
            measured = {
                k[len("measured_") :]: v
                for k, v in fast_cost.LAST_COST_PARTS.items()
                if k.startswith("measured_")
            }
            per_stream.append((measured, cost))
            ipi.append(
                {
                    layer: float(measured.get(f"infections_per_index_{layer}", np.nan))
                    for layer in LAYERS
                }
            )
        return screening_key(per_stream, fo.OUTCOME_TARGETS, fo.outcome_scale), ipi

    return evaluate


def _checks(vector, work: Path, stream: int) -> list[dict]:
    if not (work / "checks.json").exists():
        evaluate_candidate(vector, 0.0, work, dict(os.environ), stream=stream)
    return json.loads((work / "checks.json").read_text())["checks"]


def _search_phase(out, start, donors, space, workers) -> dict:
    searched = out / "searched.json"
    if searched.exists():
        return json.loads(searched.read_text())
    demo = pickle.load(open("./variable/demographic_parameters.pkl", "rb"))
    ct = pickle.load(open("./variable/processed_contact_tracing_data.pkl", "rb"))
    cheng = (ct["Cheng_contact_array"], ct["Cheng_attack_rate"], ct["norm_weights"])
    columns = np.load("./variable/Taiwan_data_matrix.npy").shape[1]
    with concurrent.futures.ProcessPoolExecutor(
        workers, initializer=fast_cost.init_worker, initargs=(demo, columns)
    ) as pool:
        result = search(
            start,
            _evaluator(pool, demo, cheng),
            donors,
            space.lower,
            space.upper,
            BUDGET,
            np.random.default_rng(RNG_SEED),
        )
    searched.write_text(json.dumps(result, default=float))
    _log(out, f"searched: S97 {result['start_key']}, {len(result['accepted'])} accepted")
    return result


def _lock(out: Path, vector: np.ndarray, record: dict) -> None:
    np.savetxt(out / "chosen_vector.txt", vector)
    digest = _sha256(out / "chosen_vector.txt")
    (out / "chosen.json").write_text(json.dumps({**record, "sha256": digest}, indent=1))
    _log(out, f"locked {record}, sha256 {digest}")


def main(argv: list[str] | None = None) -> None:
    """Run the phases B97 fixed, resuming at the first one not yet written."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--b96", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args(argv)
    if _sha256(args.start) != S97_SHA256:
        raise SystemExit(f"{args.start} is not the frozen S97 (sha256 {S97_SHA256})")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    space = parameter_space.load()
    start = np.loadtxt(args.start)
    donors = [selected_vector(r) for r in args.runs]
    result = _search_phase(out, start, donors, space, args.workers)

    # Shortlist, frozen before any of its checklists runs.
    listed = out / "shortlist.json"
    if not listed.exists():
        vectors = shortlist(start, result["accepted"])
        costs = [result["start_key"][4]] + [
            next(a["key"][4] for a in result["accepted"] if np.array_equal(a["vector"], v))
            for v in vectors[1:]
        ]
        listed.write_text(
            json.dumps(
                [
                    {"index": i, "vector": v.tolist(), "cost": c}
                    for i, (v, c) in enumerate(zip(vectors, costs, strict=True))
                ]
            )
        )
        _log(out, f"shortlist frozen: {len(vectors)} vectors")
    rows = json.loads(listed.read_text())
    for r in rows:
        per_stream = [
            _checks(np.array(r["vector"]), out / "shortlist" / f"v{r['index']}_s{s}", s)
            for s in SEARCH_STREAMS
        ]
        r["key"] = checklist_key(per_stream, r["cost"])
        _log(out, f"checklist on {SEARCH_STREAMS}, v{r['index']}: {r['key']}")

    # The list for 302, frozen before 302 runs; no improvement locks S97 without it.
    if not (out / "chosen.json").exists():
        frozen = out / "choice_list.json"
        if not frozen.exists():
            frozen.write_text(json.dumps(choice_list(rows)))
            _log(out, f"302 list frozen: {frozen.read_text()}")
        picked = json.loads(frozen.read_text())
        if not picked:
            _lock(out, start, {"index": 0, "route": "no improvement, S97 locked without 302"})
        else:
            scored = []
            for i in picked:
                checks = _checks(
                    np.array(rows[i]["vector"]), out / "choice" / f"v{i}", CHOICE_STREAM
                )
                misses, size = checklist_misses(checks)
                scored.append({"index": i, "misses": misses, "size": size, "cost": rows[i]["cost"]})
                _log(out, f"checklist on {CHOICE_STREAM}, v{i}: {misses} misses, size {size:.4g}")
            best = choose(scored)
            _lock(
                out, np.array(rows[best]["vector"]), {"index": best, "route": "302", "rows": scored}
            )

    chosen = json.loads((out / "chosen.json").read_text())
    if _sha256(out / "chosen_vector.txt") != chosen["sha256"]:
        raise SystemExit("chosen_vector.txt changed after it was locked; validation refused")
    vector = np.loadtxt(out / "chosen_vector.txt")
    b96 = np.loadtxt(args.b96)
    for name, v in (("chosen", vector), ("b96", b96)):
        for stream in VALIDATION_STREAMS:
            checks = _checks(v, out / "validation" / f"{name}_s{stream}", stream)
            _log(out, f"validation {name} on {stream}: {checklist_misses(checks)}")
    checks = _checks(vector, out / "report" / f"chosen_s{REPORT_STREAM}", REPORT_STREAM)
    _log(out, f"report on {REPORT_STREAM} (after the lock): {checklist_misses(checks)}")
    _log(out, "ALL DONE")


if __name__ == "__main__":
    main()
