# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
r"""Post-hoc directed search from the Task 10 vectors, by rules fixed before it ran (B96).

The main run's two health care failures came from one block of parameters, the shape of the
contact curve, which the firefly did not move as a whole. This searches block by block from
the Task 10 vectors: it screens on the objective, chooses among the results by the full
checklist on stream 301 and validates the chosen vector on streams 298 and 299. Its result
supplements the pre-specified main run; it does not replace it.

Usage (repository root):
    uv run python -m covsyn.calibration.directed_search OUT_DIR RUN_DIR... --base RUN_DIR \\
        --donor RUN_DIR

RUN_DIR holds selected/firefly_best.txt. --base and --donor give the two extra starts, the base
vector with the donor's contact-curve shape P[25:28] and with its whole health care block
P[21:28]. Each phase writes its result to OUT_DIR and a line to OUT_DIR/run.log; a rerun skips
the phases already written, so a stopped search resumes at the phase it was in.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np

from covsyn.calibration import fast_cost, parameter_space, seed_streams
from covsyn.calibration import firefly_optimizer as fo
from covsyn.calibration.select_by_checklist import evaluate_candidate

# The rules B96 fixed before the search ran.
SCREENING_STREAM = 250
SIMULATIONS = 3000
SEARCHED_STARTS = 3
STEPS = 120
SIGMA = 0.1
CROSSOVER_PROBABILITY = 0.5
RNG_SEED = 96
CHOICE_STREAM = seed_streams.SELECTION_STREAM
VALIDATION_STREAMS = (298, 299)
CONTACT_BLOCK_SIZE = 7
CONTACT_LAYERS = 5
COURSE_BLOCK_SIZE = 9
SHAPE = [25, 26, 27]
HEALTH_CARE = list(range(21, 28))

Score = tuple


def parameter_blocks(dim: int) -> list[list[int]]:
    """The five contact layers, the overdispersion pair, then the course in blocks of nine."""
    contact_end = CONTACT_LAYERS * CONTACT_BLOCK_SIZE
    if dim < contact_end + 2:
        raise ValueError(f"{dim} parameters is fewer than the contact blocks need")
    blocks = [list(range(i, i + CONTACT_BLOCK_SIZE)) for i in range(0, contact_end, 7)]
    blocks.append([contact_end, contact_end + 1])
    course = range(contact_end + 2, dim)
    blocks += [list(course[i : i + COURSE_BLOCK_SIZE]) for i in range(0, len(course), 9)]
    return blocks


def screening_score(measured: dict, cost: float, targets: dict, scale: Callable) -> Score:
    """Charged targets outside their band, the summed miss in scale units, then the cost."""
    misses, size = 0, 0.0
    for name, (lo, hi, weight) in targets.items():
        if weight <= 0:
            continue
        x = measured.get(name, np.nan)
        if x is None or not np.isfinite(x):
            misses, size = misses + 1, float("inf")
            continue
        miss = max(0.0, lo - x, x - hi)
        if miss > 0:
            misses += 1
            size += miss / (scale(name, lo, hi) or 1.0)
    return (misses, size, float(cost))


def checklist_score(checks: list[dict], cost: float) -> Score:
    """Judged checks strictly outside their target (ok~ included), their size, the cost.

    A miss is divided by the target's width, or by the finite end of a one-sided target.
    """
    misses, size = 0, 0.0
    for c in checks:
        if c.get("ok") is None or c.get("target") is None:
            continue
        lo, hi = c["target"]
        x = c.get("value")
        if x is None or not np.isfinite(x):
            misses, size = misses + 1, float("inf")
            continue
        miss = max(0.0, (lo - x) if lo is not None else 0.0, (x - hi) if hi is not None else 0.0)
        if miss > 0:
            misses += 1
            if lo is not None and hi is not None and hi > lo:
                unit = hi - lo
            else:
                unit = abs(lo if lo is not None else hi) or 1.0
            size += miss / unit
    return (misses, size, float(cost))


def crossover(P: np.ndarray, block: list[int], donor: np.ndarray) -> np.ndarray:
    """P with one block copied from the donor."""
    moved = P.copy()
    moved[block] = donor[block]
    return moved


def perturb(P, block, lower, upper, rng, sigma=SIGMA) -> np.ndarray:
    """P with a normal step of sigma times the bound width on the block, clipped to the bounds."""
    moved = P.copy()
    width = upper[block] - lower[block]
    moved[block] = np.clip(P[block] + rng.normal(0.0, sigma, len(block)) * width,
                           lower[block], upper[block])  # fmt: skip
    return moved


def search(start, evaluate, starts, lower, upper, steps, rng):
    """Block moves from start, kept only when the score is strictly lower.

    Returns the final vector, its score and one record per step.
    """
    if not starts:
        raise ValueError("the search needs at least one start to take blocks from")
    blocks = parameter_blocks(len(start))
    best, score, history = np.asarray(start, float).copy(), evaluate(start), []
    for step in range(steps):
        block = blocks[rng.integers(len(blocks))]
        if rng.random() < CROSSOVER_PROBABILITY:
            kind, donor = "crossover", int(rng.integers(len(starts)))
            moved = crossover(best, block, starts[donor])
        else:
            kind, donor = "perturb", -1
            moved = perturb(best, block, lower, upper, rng)
        new = evaluate(moved)
        accepted = new < score
        history.append({"step": step, "block": block[0], "kind": kind, "donor": donor,
                        "score": new, "previous": score, "accepted": accepted})  # fmt: skip
        if accepted:
            best, score = moved, new
    return best, score, history


def selected_vector(run_dir: Path) -> np.ndarray:
    """The vector a pipeline run chose, from RUN_DIR/selected/firefly_best.txt."""
    return np.loadtxt(run_dir / "selected" / "firefly_best.txt", ndmin=2)[0, 1:-1]


def _log(out: Path, line: str) -> None:
    with open(out / "run.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def _screening(pool, demo, cheng) -> Callable:
    offset = seed_streams.block_start(SCREENING_STREAM, 0, SIMULATIONS)

    def evaluate(P):
        cost = fast_cost.cost_function(P, demo, pool, *cheng, seed_offset=offset,
                                       simulations=SIMULATIONS)  # fmt: skip
        measured = {k[len("measured_"):]: v for k, v in fast_cost.LAST_COST_PARTS.items()
                    if k.startswith("measured_")}  # fmt: skip
        return screening_score(measured, cost, fo.OUTCOME_TARGETS, fo.outcome_scale)

    return evaluate


def main(argv: list[str] | None = None) -> None:
    """Run the phases B96 fixed, resuming at the first one not yet written."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    space = parameter_space.load()
    base, donor = selected_vector(args.base), selected_vector(args.donor)
    starts = [selected_vector(r) for r in args.runs]
    starts += [crossover(base, SHAPE, donor), crossover(base, HEALTH_CARE, donor)]
    names = [r.name for r in args.runs] + ["base+donor shape", "base+donor health care"]

    demo = pickle.load(open("./variable/demographic_parameters.pkl", "rb"))
    ct = pickle.load(open("./variable/processed_contact_tracing_data.pkl", "rb"))
    cheng = (ct["Cheng_contact_array"], ct["Cheng_attack_rate"], ct["norm_weights"])
    columns = np.load("./variable/Taiwan_data_matrix.npy").shape[1]
    with concurrent.futures.ProcessPoolExecutor(
        args.workers, initializer=fast_cost.init_worker, initargs=(demo, columns)
    ) as pool:
        evaluate = _screening(pool, demo, cheng)
        searched = out / "searched.json"
        if not searched.exists():
            scores = [evaluate(P) for P in starts]
            order = sorted(range(len(starts)), key=lambda i: scores[i])[:SEARCHED_STARTS]
            _log(out, "starts: " + "; ".join(f"{names[i]} {scores[i]}" for i in range(len(starts))))
            rng, results = np.random.default_rng(RNG_SEED), []
            for i in order:
                P, score, history = search(starts[i], evaluate, starts, space.lower,
                                           space.upper, STEPS, rng)  # fmt: skip
                results.append({"start": names[i], "start_score": scores[i], "score": score,
                                "vector": P.tolist(), "history": history})  # fmt: skip
                _log(out, f"searched from {names[i]}: {scores[i]} -> {score}")
            searched.write_text(json.dumps(results, default=str))
    results = json.loads(searched.read_text())

    chosen_file = out / "chosen.json"
    if not chosen_file.exists():
        rows = []
        for k, r in enumerate(results):
            work = out / "choice" / f"candidate_{k}"
            if not (work / "checks.json").exists():
                evaluate_candidate(np.array(r["vector"]), r["score"][2], work, dict(os.environ))
            checks = json.loads((work / "checks.json").read_text())["checks"]
            rows.append({"candidate": k, "start": r["start"],
                         "score": checklist_score(checks, r["score"][2])})  # fmt: skip
            _log(out, f"checklist on {CHOICE_STREAM}, candidate {k}: {rows[-1]['score']}")
        best = min(rows, key=lambda row: tuple(row["score"]))
        vector = np.array(results[best["candidate"]]["vector"])
        np.savetxt(out / "chosen_vector.txt", vector)
        digest = hashlib.sha256((out / "chosen_vector.txt").read_bytes()).hexdigest()
        chosen_file.write_text(json.dumps({**best, "sha256": digest, "rows": rows}, indent=1))
        _log(out, f"chosen candidate {best['candidate']}, locked sha256 {digest}")
    chosen = json.loads(chosen_file.read_text())
    vector = np.loadtxt(out / "chosen_vector.txt")
    if hashlib.sha256((out / "chosen_vector.txt").read_bytes()).hexdigest() != chosen["sha256"]:
        raise SystemExit("chosen_vector.txt changed after it was locked; validation refused")
    for stream in VALIDATION_STREAMS:
        work = out / "validation" / f"stream_{stream}"
        if not (work / "checks.json").exists():
            evaluate_candidate(vector, 0.0, work, dict(os.environ), stream=stream)
            checks = json.loads((work / "checks.json").read_text())["checks"]
            _log(out, f"validation on {stream}: {checklist_score(checks, 0.0)}")


if __name__ == "__main__":
    main()
