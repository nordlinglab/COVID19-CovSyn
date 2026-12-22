# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Confirmation dates of the local cases that the first-wave figure counts."""

import pandas as pd

SOURCES = "validation_reference/taiwan_local_case_sources.csv"


def test_case_19_is_confirmed_when_it_tested_positive_not_when_admitted():
    # The CDC release of 16 February 2020 (typeid=428) says case 19 was admitted on
    # 3 February as severe influenza and found positive only by the retrospective tests
    # ordered on 12 February, the one positive of 113 specimens tested by 15 February.
    sources = pd.read_csv(SOURCES, dtype=str).set_index("id")
    assert sources.loc["19", "confirmed"] == "2020-02-15"
    assert sources.loc["19", "onset"] == "2020-01-27"
