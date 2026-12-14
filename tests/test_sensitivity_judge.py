# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""The adoption rules of the health care sensitivity tests (B109, B111, B112).

The rules were fixed in each study's plan before its run; the expected verdicts follow them.
"""

from __future__ import annotations

import json

import pytest

from covsyn.validation import sensitivity_judge as sj

HC, SAR = sj.HEALTH_CARE_INFECTIONS, sj.HEALTH_CARE_SAR
R, K = sj.R_AND_K
EARLY, LATE = sj.EARLY_AND_LATE


def checks(hc=0.07, sar=1.0, ok=None, fails=(), hc_ok=True):
    """A checklist as name -> check, with the named items failing."""
    g = {
        HC: {"name": HC, "value": hc, "ok": hc_ok},
        SAR: {"name": SAR, "value": sar, "ok": True},
        R: {"name": R, "value": 1.0, "ok": True},
        K: {"name": K, "value": 0.3, "ok": True},
        EARLY: {"name": EARLY, "value": 50.0, "ok": True},
        LATE: {"name": LATE, "value": 30.0, "ok": True},
    }
    for n in fails:
        g.setdefault(n, {"name": n, "value": 0.0})["ok"] = False
    return g


def test_boost_passes_with_four_of_five_over_the_floor_and_no_new_failures():
    """B109 upper bounds: hc >= 0.062 in 4 of 5, at most one more failure, no new R or k."""
    base = {r: checks(hc=0.03) for r in range(1, 6)}
    test = {r: checks(hc=0.07) for r in range(1, 5)} | {5: checks(hc=0.05, fails=["x"])}
    v = sj.boost_verdict(test, base, criterion="floor")
    assert (v.passed, v.fails, v.base_fails, v.new_r_or_k, v.adopted) == (4, 1, 0, [], True)


def test_boost_fails_on_a_new_dispersion_failure():
    """A new k failure in any run rejects the change, however many runs reach the target."""
    base = {r: checks(hc=0.03) for r in range(1, 6)}
    test = {r: checks(hc=0.07) for r in range(1, 6)}
    test[2] = checks(hc=0.07, fails=[K])
    v = sj.boost_verdict(test, base, criterion="floor")
    assert v.new_r_or_k == [f"r2 {K}"] and v.adopted is False


def test_boost_both_criterion_needs_the_attack_rate_in_its_band_too():
    """B109 attack rates x c: both hc in 0.062-0.368 and the SAR in 0.395-1.86%."""
    base = {r: checks(hc=0.03) for r in range(1, 6)}
    test = {r: checks(hc=0.07, sar=2.0) for r in range(1, 6)}
    assert sj.boost_verdict(test, base, criterion="both").passed == 0
    assert sj.boost_verdict(test, base, criterion="floor").passed == 5


def test_boost_with_two_more_failures_is_not_adopted():
    """The total over five runs may grow by one failure at most."""
    base = {r: checks(hc=0.03) for r in range(1, 6)}
    test = {r: checks(hc=0.07) for r in range(1, 6)}
    test[1] = checks(hc=0.07, fails=["a", "b"])
    assert sj.boost_verdict(test, base, criterion="floor").adopted is False


def test_boost_refuses_an_unknown_criterion():
    """A typo must not fall back to one of the two rules."""
    with pytest.raises(ValueError, match="criterion"):
        sj.boost_verdict({}, {}, criterion="floors")


def test_rules_pass_when_all_four_hold():
    """B109 r1 calibration: hc met, no more failures than N, no new R/k or early/late vs A0."""
    v = sj.rules_verdict(checks(hc=0.07), checks(fails=["a"]), checks())
    assert v.rules == (True, True, True, True) and v.adopted


def test_rules_rule1_accepts_an_item_within_noise_unless_a_pass_is_required():
    """An item within noise (ok None) passes rule 1 in B109/B111; B112 requires ok True."""
    test = checks(hc=0.07, hc_ok=None)
    assert sj.rules_verdict(test, checks(), checks()).rules[0] is True
    assert sj.rules_verdict(test, checks(), checks(), require_pass=True).rules[0] is False


def test_rules_rule1_needs_the_floor_even_when_the_item_passes():
    """0.062 is the minimum target, whatever the checklist's interval says."""
    assert sj.rules_verdict(checks(hc=0.05), checks(), checks()).rules[0] is False


def test_rules_rule3_and_rule4_compare_with_the_unadjusted_vector():
    """A failure the unadjusted vector also has is not new."""
    test = checks(hc=0.07, fails=[K, LATE])
    assert sj.rules_verdict(test, checks(fails=[K, LATE]), checks(fails=[K, LATE])).adopted
    v = sj.rules_verdict(test, checks(fails=[K, LATE]), checks())
    assert v.rules[2:] == (False, False)


def test_load_checks_reads_a_verify_phase_d_file(tmp_path):
    """verify_phase_d writes {"checks": [...]}; items are keyed by name."""
    path = tmp_path / "checks.json"
    path.write_text(json.dumps({"cases": 3, "checks": list(checks().values())}))
    g = sj.load_checks(path)
    assert g[HC]["value"] == 0.07 and sj.failures(g) == set()


def test_failures_of_an_empty_checklist_are_none():
    """No items, no failures."""
    assert sj.failures({}) == set()
