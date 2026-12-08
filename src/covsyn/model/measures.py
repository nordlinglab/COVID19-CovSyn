# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Population measures of Taiwan's first wave as a factor on transmission (B106).

The professor (2026-12-07) asked that the probability of infecting another person reflect the
government's restrictions and people's awareness: many infections before any restriction, fewer
as measures came. Ng et al. (2021, JAMA Internal Medicine,
https://doi.org/10.1001/jamainternmed.2021.1644) estimate that Taiwan's population-based
measures (distancing, face masks) alone cut the reproduction number from 2.50 to 1.30, a 48%
reduction (35% and 57% for a counterfactual R0 of 2.00 and 3.00), and their influenza
surveillance shows the transmission falling between 2020-01-21, the first confirmed case, and a
month later. A contact made before MEASURES_START takes the early factor, from MEASURES_FULL on
the late factor, and the factor falls linearly in between. The calibrated model reflects the
measures of the calibration data, so the late factor is 1 in the main variant and the early one
2.50 / 1.30 = 1.92; the case-based measures (tracing, quarantine) are mechanisms of the model
and are not in this factor. The factor goes by the date of the contact (OpenAI review of
2026-12-09).
"""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

MEASURES_START = date(2020, 1, 21)
MEASURES_FULL = date(2020, 2, 21)
NG2021_EARLY_FACTOR = 2.50 / 1.30


@dataclass(frozen=True)
class MeasuresTimeline:
    """The measures factor of one first-wave run.

    Attributes:
        day_zero: Calendar date of simulation day 0.
        early: Factor on a contact made before MEASURES_START.
        late: Factor on a contact made from MEASURES_FULL on.
    """

    day_zero: date
    early: float
    late: float

    def __post_init__(self) -> None:
        """Refuse a factor that is not finite and positive."""
        for name in ("early", "late"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"measures factor {name} = {value} must be finite and positive")

    def factor_on(self, day: date) -> float:
        """The factor on a contact made on this calendar date."""
        if day < MEASURES_START:
            return float(self.early)
        if day >= MEASURES_FULL:
            return float(self.late)
        share = (day - MEASURES_START).days / (MEASURES_FULL - MEASURES_START).days
        return float(self.early + share * (self.late - self.early))

    def factors(self, first_day: int, n_days: int) -> np.ndarray:
        """The factors of n_days consecutive simulation days starting at first_day."""
        start = self.day_zero + timedelta(days=int(first_day))
        return np.array([self.factor_on(start + timedelta(days=k)) for k in range(int(n_days))])
