# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""The checklist judges the late health care share by the calibration's interval (2026-12-12).

The checklist used 20-50% and the objective 25-50% for the same target, Cheng 2020's 36.7%;
the main result's 23.3% passed one and failed the other. The user chose 25-50% for both.
"""

from __future__ import annotations

from covsyn.calibration.firefly_optimizer import OUTCOME_TARGETS
from covsyn.validation import verify_phase_d


def test_checklist_late_share_interval_is_25_to_50_percent():
    """The checklist interval is 25-50%, in percent."""
    assert verify_phase_d.LATE_SHARE_TARGET == (25.0, 50.0)


def test_checklist_late_share_interval_equals_the_objective_interval():
    """The checklist and the objective cannot judge the same target by different intervals."""
    lo, hi, _ = OUTCOME_TARGETS["medical_late_share"]
    assert verify_phase_d.LATE_SHARE_TARGET == (100 * lo, 100 * hi)
