# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Daily contacts, infections and attack rate by day from onset, per contact setting.

The earlier version's supplement showed, for each setting, the contacts an index case meets on
each day from its onset, the infections on each day and their ratio
(plot_results.plot_contact_day_vs_infection_day). This redraws it from the cheng2020 runs,
each a cohort of index cases, without Cheng's recording rule: every contact day counts.

Usage (repository root, after uv sync):
    uv run covsyn-contact-days CHENG2020_DIR OUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from covsyn.calibration.cheng_recording import MATRIX
from covsyn.figures.reproduce_wu2025 import _style, _write_csv, iter_runs

LAYERS = ("household", "school", "workplace", "health_care", "municipality")
LABELS = {
    "household": "Household",
    "school": "School",
    "workplace": "Workplace",
    "health_care": "Health care",
    "municipality": "Community",
}
# The earlier version's x-axis, -20 to 30 days from onset.
WINDOW = np.arange(-20, 31)


def daily_counts(
    courses: list[dict], contacts: list[dict], layer: str, window: np.ndarray = WINDOW
) -> tuple[np.ndarray, np.ndarray]:
    """Contact days and infections of one setting, per day from onset, summed over the cases.

    A contact met on several days counts on each of them; an infection counts on the day it
    happens. Cases without symptoms have no onset and are left out, as in the earlier version.
    Community event contacts are expected counts per day (B54), as in the Cheng record.

    Args:
        courses: The run's course of disease records.
        contacts: The run's contact records, one per course.
        layer: One of LAYERS.
        window: The days from onset to count; other days are left out.

    Returns:
        Contact days and infections per day of the window.

    Raises:
        ValueError: An unknown layer.
    """
    if layer not in LAYERS:
        raise ValueError(f"layer must be one of {LAYERS}, not {layer!r}")
    first, size = int(window[0]), len(window)
    contact_days, infections = np.zeros(size), np.zeros(size)

    def add(target: np.ndarray, offsets: np.ndarray, weights: np.ndarray | None = None) -> None:
        index = np.asarray(offsets, dtype=int) - first
        inside = (index >= 0) & (index < size)
        target += np.bincount(
            index[inside],
            weights=None if weights is None else np.asarray(weights)[inside],
            minlength=size,
        )

    for course, contact in zip(courses, contacts, strict=True):
        onset = course["incubation_period"]
        if onset is None or np.isnan(onset):
            continue
        onset = int(onset)
        matrix = np.asarray(contact[MATRIX[layer]], dtype=bool)
        events = contact.get("municipality_event_mask") if layer == "municipality" else None
        rows = matrix.shape[0] if matrix.ndim == 2 else 0
        keep = np.ones(rows, dtype=bool) if events is None else ~np.asarray(events, dtype=bool)
        if rows and matrix.shape[1]:
            _, met_days = np.nonzero(matrix[keep])
            add(contact_days, met_days - onset)
            times = np.full(rows, np.nan)
            recorded = np.asarray(
                contact.get(f"{layer}_effective_contacts_infection_time") or [], dtype=float
            )
            times[: len(recorded)] = recorded  # the synthesis stops when the population runs out
            infected = times[keep]
            infected = infected[~np.isnan(infected)]
            add(infections, np.floor(infected) - onset)
        if events is not None:
            days = np.arange(len(contact["municipality_event_expected_contacts"]))
            add(contact_days, days - onset, contact["municipality_event_expected_contacts"])
            expected = contact.get("municipality_event_expected_infections")
            if expected is not None:
                add(infections, days - onset, expected)
    return contact_days, infections


def summary(
    layer: str, window: np.ndarray, contacts: np.ndarray, infections: np.ndarray
) -> list[dict[str, Any]]:
    """Mean and central 95% over the runs of the contacts, infections and attack rate per day.

    Args:
        layer: The setting, for the rows' label.
        window: The days from onset.
        contacts: Contact days, one run per row.
        infections: Infections, one run per row.

    Raises:
        ValueError: No runs.
    """
    if len(contacts) == 0:
        raise ValueError("no simulation runs to summarise")
    with np.errstate(invalid="ignore", divide="ignore"):
        attack = np.where(contacts > 0, infections / np.where(contacts > 0, contacts, 1), np.nan)
    rows = []
    for k, day in enumerate(window):
        row: dict[str, Any] = {"layer": layer, "day_from_onset": int(day)}
        for name, values in (
            ("contacts", contacts[:, k]),
            ("infections", infections[:, k]),
            ("attack_rate", attack[:, k] * 100),
        ):
            defined = values[~np.isnan(values)]
            if len(defined):
                lb, ub = np.percentile(defined, [2.5, 97.5])
                row.update(
                    {f"{name}_mean": float(defined.mean()), f"{name}_lb": lb, f"{name}_ub": ub}
                )
            else:
                row.update({f"{name}_{s}": float("nan") for s in ("mean", "lb", "ub")})
        rows.append(row)
    return rows


def figure(directory: Path, out_dir: Path, window: np.ndarray = WINDOW) -> None:
    """Draw the five settings from the cheng2020 runs in directory and write their CSV."""
    _style()
    per_layer: dict[str, tuple[list, list]] = {layer: ([], []) for layer in LAYERS}
    cases = 0
    for courses, contacts in iter_runs(directory):
        cases += len(courses)
        for layer in LAYERS:
            c, i = daily_counts(courses, contacts, layer, window)
            per_layer[layer][0].append(c)
            per_layer[layer][1].append(i)
    runs = len(per_layer[LAYERS[0]][0])
    fig, axes = plt.subplots(len(LAYERS), 1, figsize=(12, 2.6 * len(LAYERS)), sharex=True)
    rows: list[dict[str, Any]] = []
    for ax, layer in zip(axes, LAYERS, strict=True):
        layer_rows = summary(layer, window, *(np.array(x) for x in per_layer[layer]))
        rows += layer_rows

        def column(name: str, rs: list[dict[str, Any]] = layer_rows) -> np.ndarray:
            return np.array([r[name] for r in rs])

        for key, shift, colour, label in (
            ("contacts", 0.2, "#1f78b4", "Contact days"),
            ("infections", -0.2, "#ff7f00", "Infections"),
        ):
            mean = column(f"{key}_mean")
            ax.bar(window + shift, mean, width=0.4, color=colour, label=label)
            ax.errorbar(
                window + shift,
                mean,
                yerr=[
                    np.maximum(mean - column(f"{key}_lb"), 0),
                    np.maximum(column(f"{key}_ub") - mean, 0),
                ],
                fmt="none",
                ecolor="k",
                capsize=1,
                linewidth=0.8,
            )
        ax.set_ylabel(f"{LABELS[layer]}\nper run")
        ax.grid(True, axis="y", linestyle="dotted", alpha=0.7)
        twin = ax.twinx()
        attack = column("attack_rate_mean")
        twin.errorbar(
            window,
            attack,
            yerr=[
                np.maximum(attack - column("attack_rate_lb"), 0),
                np.maximum(column("attack_rate_ub") - attack, 0),
            ],
            fmt=".--",
            color="#33a02c",
            capsize=1,
            linewidth=0.8,
        )
        twin.set_ylabel("Attack rate (%)", color="#33a02c")
        twin.tick_params(axis="y", colors="#33a02c")
        twin.set_ylim(bottom=0)
        if layer == LAYERS[0]:
            ax.legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("Days from onset")
    axes[-1].set_xlim(window[0] - 1, window[-1] + 1)
    plt.tight_layout()
    fig.savefig(out_dir / "contact_days_by_setting.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    _write_csv(out_dir / "contact_days_by_setting.csv", rows)
    print(f"{runs} runs, {cases} cases")


def main() -> None:
    """Draw the figure from the cheng2020 runs named on the command line."""
    directory, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    figure(directory, out)


if __name__ == "__main__":
    main()
