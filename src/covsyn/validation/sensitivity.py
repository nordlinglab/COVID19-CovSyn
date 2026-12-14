# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""covsyn-sensitivity: the health care and asymptomatic sensitivity tests (B108-B112).

Ported on 2026-12-14 from the study scripts of 2026-12-09 and 12-10, which are kept with their
results (archive tags archive/b108-asymptomatic-scan, archive/b109-revisit-screens,
archive/b109-r1-recalibration, archive/b112-option-b). Subcommands:

- vector SRC OUT VARIANT: write OUT/param/firefly_best.txt, the test vector derived from a
  calibrated firefly_best.txt (sensitivity_vectors).
- checklist PARAM OUT --stream S --age-rr FILE: 1,000 spread_Taiwan_weight and 1,000
  taiwan_first_outbreak simulations of PARAM/firefly_best.txt on stream S, then verify_phase_d
  into OUT/checks.json; an OUT that already has checks.json is skipped, so a rerun resumes.
- config BASE OUT --name NAME: a covsyn-pipeline configuration for a recalibration, the base
  run's settings under another name, with the revisit rule and, for B112, without the Cheng
  health care attack-rate term.
- judge boost / judge rules: the adoption rules (sensitivity_judge).
- summary FILE...: the items the plans report, one line per checklist.

The local adjustment of B111 is covsyn-health-care-refit, and the closure times of a
recalibrated vector are refitted with covsyn-closure-refit.

Usage (CovSyn root, after uv sync): uv run covsyn-sensitivity SUBCOMMAND ...
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

from covsyn.model.scenario import HOSPITAL_RULES_OPTIONS
from covsyn.validation import sensitivity_judge as sj
from covsyn.validation import sensitivity_vectors as sv

RUNS = 1000
DESIGNS = (("spread_Taiwan_weight", "spread"), ("taiwan_first_outbreak", "first"))
SUMMARY_ITEMS = (
    sj.HEALTH_CARE_INFECTIONS,
    sj.HEALTH_CARE_SAR,
    *sj.EARLY_AND_LATE,
    *sj.R_AND_K,
    "asymptomatic share, all index infections",
    "index infections detected, asymptomatic",
)


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Run one command; a failure stops the test (subprocess.CalledProcessError)."""
    subprocess.run(cmd, check=True, env=env)


def vector(args: argparse.Namespace) -> None:
    """Write the test vector of one variant."""
    base, index, cost = sv.read_vector(args.src)
    upper = np.load(args.box)["upper"] if args.box else None
    v, note = sv.variant(
        base, args.variant, mode=args.mode, share=args.share, scale=args.scale,
        which=args.which, upper=upper,
    )
    sv.write_vector(args.out / "param" / "firefly_best.txt", v, index, cost)
    if note:
        print(note)


def checklist(args: argparse.Namespace) -> None:
    """Simulate both designs and write the checklist, unless it exists."""
    checks = args.out / "checks.json"
    if checks.exists():
        print(f"{checks} exists; skipped")
        return
    rules = ["--hospital-rules", args.hospital_rules] if args.hospital_rules else []
    outputs = []
    for mode, name in DESIGNS:
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        outputs.append(str(out))
        run([sys.executable, "-m", "covsyn.model.data_synthesis_main", "--mode", mode,
             "--monte_carlo_number", str(args.runs), "--result_path", str(out),
             "--parameter_path", str(args.param), "--stream", str(args.stream), *rules])
    env = {**os.environ, "AGE_RR_FILE": str(args.age_rr)}
    run([sys.executable, "-m", "covsyn.validation.verify_phase_d", *outputs, str(checks)], env=env)


def set_key(text: str, table: str, key: str, value: str, comment: str) -> str | None:
    """Set key = value in [table] of a TOML text, keeping everything else.

    Returns:
        The new text, or None when the text has no [table].
    """
    header = re.search(rf"(?m)^\[{re.escape(table)}\][ \t]*(#.*)?$", text)
    if header is None:
        return None
    nxt = re.search(r"(?m)^\[", text[header.end():])
    end = header.end() + (nxt.start() if nxt else len(text) - header.end())
    body = text[header.end():end]
    line = f"{key} = {value}   # {comment}"
    body, replaced = re.subn(rf"(?m)^{re.escape(key)}[ \t]*=.*$", line, body)
    if not replaced:
        body = f"\n{line}" + body
    return text[:header.end()] + body + text[end:]


def config(args: argparse.Namespace) -> None:
    """Write a recalibration configuration from the base run's."""
    text = args.base.read_text()
    text, renamed = re.subn(r"(?m)^config_name = .*$", f'config_name = "{args.name}"', text)
    if not renamed:
        sys.exit(f"{args.base} has no config_name to replace")
    if args.omit_cheng_health_care_attack:
        changed = set_key(text, "optimise", "cheng_health_care_attack", '"omitted"',
                          "B112 option b")
        if changed is None:
            sys.exit(f"{args.base} has no [optimise] table to omit the Cheng term in")
        text = changed
    if args.hospital_rules:
        value = f'"{args.hospital_rules}"'
        changed = set_key(text, "model", "hospital_rules", value, "B109 A")
        text = changed if changed is not None else (
            text + f"\n[model]\nhospital_rules = {value}   # B109 A\n")
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        sys.exit(f"the configuration written from {args.base} is not valid TOML: {e}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)


def judge(args: argparse.Namespace) -> None:
    """Print the verdict of a boost or rules test."""
    if args.kind == "boost":
        if len(args.base) != len(args.test):
            sys.exit(
                f"pair one base with each test: {len(args.base)} bases, {len(args.test)} tests"
            )
        base = {r: sj.load_checks(p) for r, p in enumerate(args.base, 1)}
        test = {r: sj.load_checks(p) for r, p in enumerate(args.test, 1)}
        v = sj.boost_verdict(test, base, args.criterion)
        for r, g in test.items():
            new = sorted(sj.failures(g) - sj.failures(base[r]))
            print(f"  r{r}: {line(g)}; new: {'; '.join(new)}")
        verdict = "ADOPTED" if v.adopted else "NOT ADOPTED"
        print(f"{args.criterion}: target in {v.passed}/{len(test)}, failures {v.fails} against "
              f"{v.base_fails}, new R/k {v.new_r_or_k} -> {verdict}")
        return
    test, main, unadjusted = (sj.load_checks(p) for p in args.files)
    v = sj.rules_verdict(test, main, unadjusted, require_pass=args.require_pass)
    for name, g in (("test", test), ("main", main), ("unadjusted", unadjusted)):
        print(f"{name}: {line(g)}")
    print(", ".join(f"rule{i} {r}" for i, r in enumerate(v.rules, 1)))
    print("ADOPTED" if v.adopted else "NOT ADOPTED")


def line(g: sj.Checks) -> str:
    """The reported items and the failures of one checklist."""
    values = [f"{n} {g[n]['value']:.4g}" for n in SUMMARY_ITEMS if n in g]
    fails = sj.failures(g)
    return "; ".join(values) + f"; failures {len(fails)}: {', '.join(sorted(fails))}"


def summary(args: argparse.Namespace) -> None:
    """Print one line per checklist."""
    for path in args.files:
        print(f"{path}: {line(sj.load_checks(path))}")


def parser() -> argparse.ArgumentParser:
    """The command line."""
    p = argparse.ArgumentParser(prog="covsyn-sensitivity", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("vector", help="write a test vector")
    v.add_argument("src", type=Path)
    v.add_argument("out", type=Path)
    v.add_argument("variant", choices=sv.VARIANTS)
    v.add_argument("--mode", type=int, default=0)
    v.add_argument("--share", type=float)
    v.add_argument("--scale", type=float, default=1.0)
    v.add_argument("--which", choices=sv.UPPER_BOUND_TARGETS, default="both")
    v.add_argument("--box", type=Path, help="initial population file with the upper bounds")
    v.set_defaults(func=vector)
    c = sub.add_parser("checklist", help="simulate and check one vector")
    c.add_argument("param", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--stream", type=int, required=True)
    c.add_argument("--age-rr", type=Path, required=True)
    c.add_argument("--hospital-rules", choices=HOSPITAL_RULES_OPTIONS)
    c.add_argument("--runs", type=int, default=RUNS)
    c.set_defaults(func=checklist)
    g = sub.add_parser("config", help="write a recalibration configuration")
    g.add_argument("base", type=Path)
    g.add_argument("out", type=Path)
    g.add_argument("--name", required=True)
    g.add_argument("--hospital-rules", choices=HOSPITAL_RULES_OPTIONS)
    g.add_argument("--omit-cheng-health-care-attack", action="store_true")
    g.set_defaults(func=config)
    j = sub.add_parser("judge", help="apply a test's adoption rules")
    jsub = j.add_subparsers(dest="kind", required=True)
    b = jsub.add_parser("boost")
    b.add_argument("--criterion", choices=sj.BOOST_CRITERIA, required=True)
    b.add_argument("--base", nargs="+", type=Path, required=True)
    b.add_argument("--test", nargs="+", type=Path, required=True)
    r = jsub.add_parser("rules")
    r.add_argument("files", nargs=3, type=Path, metavar=("TEST", "MAIN", "UNADJUSTED"))
    r.add_argument("--require-pass", action="store_true")
    j.set_defaults(func=judge)
    s = sub.add_parser("summary", help="report checklists")
    s.add_argument("files", nargs="+", type=Path)
    s.set_defaults(func=summary)
    return p


def main(argv: list[str] | None = None) -> None:
    """Entry point of covsyn-sensitivity."""
    args = parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
