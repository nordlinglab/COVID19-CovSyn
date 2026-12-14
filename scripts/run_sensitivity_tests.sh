#!/usr/bin/env bash
# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Rerun the health care and asymptomatic sensitivity tests of the preprint (B108-B112) with the
# packaged commands: covsyn-sensitivity, covsyn-pipeline, covsyn-closure-refit and
# covsyn-health-care-refit. The original runs of 2026-12-09 and 12-10 are kept under the archive
# tags archive/b108-asymptomatic-scan, archive/b109-revisit-screens,
# archive/b109-r1-recalibration and archive/b112-option-b.
#
# Inputs (environment variables, all required):
#   OUT           a new directory for every output; run.log there has one line per finished step
#   VISIT_VECTORS the visit-variant vectors after the closure refit: rN_fit/param/firefly_best.txt
#   VISIT_TABLES  the visit-variant calibration tables: *visit-rN/age_rr_independent.json
#   VISIT_CONFIGS the visit-variant production configurations: production-*-visit-rN.toml
#   MAIN_VECTORS  the main result's vectors after the closure refit: rN_fit/param/firefly_best.txt
#   MAIN_TABLES   the main result's calibration tables: *production-gplan-n24-a0p4-rN/...
# Run from the CovSyn root after uv sync; rerun to resume, a finished step is skipped.
# Usage: OUT=... VISIT_VECTORS=... ... bash scripts/run_sensitivity_tests.sh
set -euo pipefail
: "${OUT:?}" "${VISIT_VECTORS:?}" "${VISIT_TABLES:?}" "${VISIT_CONFIGS:?}" "${MAIN_VECTORS:?}"
: "${MAIN_TABLES:?}"
mkdir -p "$OUT"
note() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$OUT/run.log"; }
done_step() { grep -q " DONE $1\$" "$OUT/run.log" 2>/dev/null; }
trap 'note "FAILED at line $LINENO"' ERR
sens() { uv run covsyn-sensitivity "$@"; }
one() { # the single path a glob names; a missing or ambiguous input stops the run
  local hits=("$@")
  [ "${#hits[@]}" -eq 1 ] && [ -e "${hits[0]}" ] || { note "FAILED: expected one of $*"; exit 1; }
  echo "${hits[0]}"
}
visit_vector() { echo "$VISIT_VECTORS/r$1_fit/param/firefly_best.txt"; }
visit_age() { one "$VISIT_TABLES"/*visit-r"$1"/age_rr_independent.json; }
main_age() { one "$MAIN_TABLES"/*production-gplan-n24-a0p4-r"$1"/age_rr_independent.json; }
note "commit $(git rev-parse --short=7 HEAD)"
# Check every input here, in this shell: a failed lookup inside $(...) would not stop the run.
for r in 1 2 3 4 5; do
  [ -s "$(visit_vector $r)" ] || { note "FAILED: no $(visit_vector $r)"; exit 1; }
  visit_age $r > /dev/null
done
main_age 1 > /dev/null
[ -s "$MAIN_VECTORS/r1_fit/param/firefly_best.txt" ] || { note "FAILED: no main vector"; exit 1; }
one "$VISIT_CONFIGS"/production-*-visit-r1.toml > /dev/null

# name, source vector, stream, age file, variant arguments...
variant_check() {
  local name=$1 src=$2 stream=$3 age=$4 d=$OUT/$1
  shift 4
  [ -s "$d/checks.json" ] && return 0
  sens vector "$src" "$d" "$@" > "$d.vector.log" 2>&1
  sens checklist "$d/param" "$d" --stream "$stream" --age-rr "$age" > "$d.log" 2>&1
  note "$name done"
}

# B108: asymptomatic ascertainment, runs 1 and 4, stream 300.
if ! done_step b108; then
  for r in 1 4; do
    variant_check "b108_r${r}_base_own" "$(visit_vector $r)" 300 "$(visit_age $r)" asymptomatic --mode 0
    for m in 1 2; do
      for a in 0.237 0.35 0.5 0.65 0.8; do
        variant_check "b108_r${r}_m${m}_$a" "$(visit_vector $r)" 300 "$(visit_age $r)" \
          asymptomatic --mode $m --share $a
      done
    done
  done
  sens summary "$OUT"/b108_r*/checks.json > "$OUT/b108_summary.txt"
  note "DONE b108"
fi

# B109: revisit modes 0, 2, 3; attack rates x c; upper bounds; all five runs, stream 290.
if ! done_step b109; then
  for r in 1 2 3 4 5; do
    for m in 0 2 3; do
      variant_check "b109_r${r}_m$m" "$(visit_vector $r)" 290 "$(visit_age $r)" revisit --mode $m
    done
    for c in 1.5 2 3 4 4.5; do
      variant_check "b109_r${r}_c$c" "$(visit_vector $r)" 290 "$(visit_age $r)" attack-scale --scale $c
    done
    for w in contacts attack both; do
      variant_check "b109_r${r}_$w" "$(visit_vector $r)" 290 "$(visit_age $r)" upper-bound \
        --which $w --box variable/initial_population_v2.npz
    done
  done
  base=("$OUT"/b109_r{1..5}_m2/checks.json)
  sens summary "$OUT"/b109_r*_m*/checks.json > "$OUT/b109_screen.txt"
  for c in 1.5 2 3 4 4.5; do
    sens judge boost --criterion both --base "${base[@]}" --test "$OUT"/b109_r{1..5}_c$c/checks.json
  done > "$OUT/b109_attack_scale.txt"
  for w in contacts attack both; do
    sens judge boost --criterion floor --base "${base[@]}" --test "$OUT"/b109_r{1..5}_$w/checks.json
  done > "$OUT/b109_upper_bounds.txt"
  note "DONE b109"
fi

# name, configuration flags...: a run-1 recalibration under the revisit rule, its closure refit.
# The run is the one whose directory the pipeline printed first in this step's own pipeline.log,
# so a run another process started is never resumed or adopted. config.sha256 pins the
# configuration of the first attempt, and every rerun, a finished step's too, stops when the
# configuration differs. A step directory without config.sha256 was begun by an earlier version
# of this script, whose run and configuration cannot be checked, so it stops the run as well.
# Each stop asks for a new OUT, as later steps' DONE lines and checklists depend on this step's
# run. The finished run is recorded in run_dir.txt.
recalibrate() {
  local name=$1 d=$OUT/$1 run
  shift
  if [ -d "$d" ] && [ ! -f "$d/config.sha256" ]; then
    note "FAILED $name: $d was begun by an earlier version of this script; start again with a new OUT"
    exit 1
  fi
  sens config "$(one "$VISIT_CONFIGS"/production-*-visit-r1.toml)" "$d/config.toml" \
    --name "production-gplan-n24-a0p4-$name-r1" --hospital-rules b109a "$@"
  if [ -f "$d/config.sha256" ]; then
    (cd "$d" && shasum -a 256 -c config.sha256 > /dev/null 2>&1) || {
      note "FAILED $name: configuration changed since the first attempt; start again with a new OUT"
      exit 1
    }
  fi
  (cd "$d" && shasum -a 256 config.toml > config.sha256)
  run=$(own_run "$d")
  if [ -s "$d/run_dir.txt" ] && [ "$(cat "$d/run_dir.txt")" != "$run" ]; then
    note "FAILED $name: $(cat "$d/run_dir.txt") was not started by $d; start again with a new OUT"
    exit 1
  fi
  done_step "$name" && return 0
  if [ ! -s "$d/run_dir.txt" ]; then
    if [ -z "$run" ]; then
      uv run covsyn-pipeline --config "$d/config.toml" >> "$d/pipeline.log" 2>&1 || true
      run=$(own_run "$d")
    elif ! grep -q "ALL DONE" "$run/pipeline.log" 2>/dev/null; then
      uv run covsyn-pipeline --resume "$(basename "$run")" >> "$d/pipeline.log" 2>&1 || {
        note "FAILED $name: could not resume $(basename "$run"); start again with a new OUT"
        exit 1
      }
    fi
    grep -q "ALL DONE" "$run/pipeline.log" 2>/dev/null \
      || { note "FAILED $name: pipeline ${run:+$(basename "$run") }did not finish"; exit 1; }
    echo "$run" > "$d/run_dir.txt"
  fi
  run=$(cat "$d/run_dir.txt")
  uv run covsyn-closure-refit "$d/closure" 20 "$run/selected/firefly_best.txt" > "$d/closure.log" 2>&1
  note "DONE $name"
}
# the run directory this step's pipeline printed first, or nothing
own_run() {
  [ -f "$1/pipeline.log" ] || return 0
  sed -n 's/.*run directory //p' "$1/pipeline.log" | head -1
}
# name, stream, vector directory, age file, hospital rules
plain_check() {
  local d=$OUT/$1 rules=()
  [ -n "${5:-}" ] && rules=(--hospital-rules "$5")
  [ -s "$d/checks.json" ] && return 0
  sens checklist "$3" "$d" --stream "$2" --age-rr "$4" ${rules[@]+"${rules[@]}"} > "$d.log" 2>&1
  note "$1 done"
}
# a recalibration's age risk ratio file, in the tables directory of the run recorded for it
cal_age() {
  local run
  run=$(cat "$OUT/$1/run_dir.txt")
  one "$(dirname "$(dirname "$run")")/tables/$(basename "$run")/age_rr_independent.json"
}

# B109 A: recalibration of run 1 under the revisit rule, judged on stream 293.
recalibrate b109a
age_c=$(cal_age b109a)
plain_check s293_C 293 "$OUT/b109a/closure/r1_fit/param" "$age_c" b109a
plain_check s293_N 293 "$MAIN_VECTORS/r1_fit/param" "$(main_age 1)" ""
plain_check s293_A0 293 "$VISIT_VECTORS/r1_fit/param" "$(visit_age 1)" b109a
sens judge rules "$OUT"/s293_{C,N,A0}/checks.json > "$OUT/b109a_judge.txt"

# B111: local health care adjustment of that calibration, judged on stream 294.
if ! done_step b111; then
  uv run covsyn-health-care-refit "$(cat "$OUT/b109a/run_dir.txt")" "$OUT/b111/refit" 0 \
    > "$OUT/b111.refit.log" 2>&1
  uv run covsyn-closure-refit "$OUT/b111/closure" 20 "$OUT/b111/refit/param/firefly_best.txt" \
    > "$OUT/b111.closure.log" 2>&1
  note "DONE b111"
fi
plain_check s294_H 294 "$OUT/b111/closure/r1_fit/param" "$age_c" b109a
plain_check s294_N 294 "$MAIN_VECTORS/r1_fit/param" "$(main_age 1)" ""
plain_check s294_A0 294 "$VISIT_VECTORS/r1_fit/param" "$(visit_age 1)" b109a
plain_check s294_C 294 "$OUT/b109a/closure/r1_fit/param" "$age_c" b109a
sens judge rules "$OUT"/s294_{H,N,A0}/checks.json > "$OUT/b111_judge.txt"

# B112 option b: recalibration without the Cheng health care attack rates, stream 295.
recalibrate b109a-hcomit --omit-cheng-health-care-attack
age_b=$(cal_age b109a-hcomit)
plain_check s295_B 295 "$OUT/b109a-hcomit/closure/r1_fit/param" "$age_b" b109a
plain_check s295_N 295 "$MAIN_VECTORS/r1_fit/param" "$(main_age 1)" ""
plain_check s295_A0 295 "$VISIT_VECTORS/r1_fit/param" "$(visit_age 1)" b109a
plain_check s295_C 295 "$OUT/b109a/closure/r1_fit/param" "$age_c" b109a
sens judge rules "$OUT"/s295_{B,N,A0}/checks.json --require-pass > "$OUT/b112_judge.txt"
note "SENSITIVITY.ALL.DONE"
