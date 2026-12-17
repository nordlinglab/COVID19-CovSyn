# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""The supplementary table of the main model's 208 parameters, as a LaTeX longtable.

Each row gives the main result's value, the range over the five calibration results, the range
of the initial population, and the search bounds; a parameter whose bounds are equal is fixed.
The positions follow data_synthesis_main.run_covid and data_synthesize, which read the vector.

Usage:
    covsyn-parameter-table OUT --main R1 --runs R1 R2 ... --bounds BOUND --initial INITIAL
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_PARAMETERS = 208
# firefly_best.txt keeps 7 decimals, so a value at its bound can lie up to 5e-8 outside it
# (as in calibration.task10_summary.ROUNDING).
ROUNDING = 6e-8
SETTINGS = ("household", "school", "workplace", "health care", "community")
SETTING_KEYS = ("H", "S", "W", "C", "M")


@dataclass(frozen=True)
class Parameter:
    """One position of the parameter vector."""

    index: int
    group: str
    symbol: str
    description: str


@dataclass(frozen=True)
class Row:
    """One table row: a parameter and its values."""

    parameter: Parameter
    estimate: float
    run_min: float
    run_max: float
    initial_min: float
    initial_max: float
    lower: float
    upper: float

    @property
    def fixed(self) -> bool:
        """True when the search bounds are equal."""
        return self.lower == self.upper


GROUP_TITLES = {
    "contact": "Contact process",
    "course": "Course of disease",
    "susceptibility": "Susceptibility and immunity",
    "attack": "Daily attack-rate templates",
    "other": "Superspreading, community, work group and tracing",
}


def _contact_parameters() -> list[Parameter]:
    """P[0:35]: seven per setting, in the order draw_contacts_each_day reads them."""
    out = []
    for s, (name, key) in enumerate(zip(SETTINGS, SETTING_KEYS, strict=True)):
        first = (
            ("q", f"probability of meeting a {name} group member")
            if name not in ("health care", "community")
            else ("q", "share of the facility's daily patients met as health care contacts")
            if name == "health care"
            else ("s", "shift of the community contact count")
        )
        items = (
            first,
            ("r", f"{name} contact probability on a day after a day with contact"),
            ("h", f"{name} contact probability when healthy"),
            ("u", f"{name} contact probability when ill"),
            (r"\kappa", f"{name} steepness of the logistic curves"),
            ("t_{S}", f"{name} start of the ill phase, days from onset"),
            ("w", f"{name} length of the ill phase, days"),
        )
        for j, (sym, text) in enumerate(items):
            symbol = f"${sym}_{{{key}}}$" if sym != "t_{S}" else f"$t_{{S,{key}}}$"
            if sym == "s":  # the methods write the community shift as plain s (Eq community)
                symbol = "$s$"
            out.append(Parameter(7 * s + j, "contact", symbol, text))
    return out


_COURSE = (
    # (index, symbol, description), positions of data_synthesis_main.run_covid
    (37, r"$k_L$", "latent period, Gamma shape"),
    (38, r"$\theta_L$", "latent period, Gamma scale (days)"),
    (39, r"$k_F$", "infectious period, Gamma shape"),
    (40, r"$\theta_F$", "infectious period, Gamma scale (days)"),
    (41, r"$k_W$", "pre-onset window, Gamma shape"),
    (42, r"$\theta_W$", "pre-onset window, Gamma scale (days)"),
    (43, r"$k_{SC}$", "onset to symptom-driven isolation, Gamma shape"),
    (44, r"$\theta_{SC}$", "onset to symptom-driven isolation, Gamma scale (days)"),
    (45, r"$l_{SC}$", "onset to symptom-driven isolation, shift (days)"),
    (46, r"$k_{AR}$", "infection to closure without symptoms, Gamma shape"),
    (47, r"$\theta_{AR}$", "infection to closure without symptoms, Gamma scale (days)"),
    (48, r"$l_{AR}$", "infection to closure without symptoms, shift (days)"),
    (49, r"$k_{SI}$", "onset to intensive care, Gamma shape"),
    (50, r"$\theta_{SI}$", "onset to intensive care, Gamma scale (days)"),
    (51, r"$l_{SI}$", "onset to intensive care, shift (days)"),
    (52, r"$k_{SR}$", "onset to closure with symptoms, Gamma shape"),
    (53, r"$\theta_{SR}$", "onset to closure with symptoms, Gamma scale (days)"),
    (54, r"$l_{SR}$", "onset to closure with symptoms, shift (days)"),
    (55, r"$k_{IR}$", "intensive care to closure, Gamma shape"),
    (56, r"$\theta_{IR}$", "intensive care to closure, Gamma scale (days)"),
    (57, r"$l_{IR}$", "intensive care to closure, shift (days)"),
    (58, r"$k_{D}$", "infection to death, Gamma shape"),
    (59, r"$\theta_{D}$", "infection to death, Gamma scale (days)"),
    (60, r"$k_{N}$", "negative test before confirmation, Gamma shape"),
    (61, r"$\theta_{N}$", "negative test before confirmation, Gamma scale (days)"),
    (62, r"$l_{N}$", "negative test before confirmation, shift (days)"),
)
_SUSCEPTIBILITY = (
    (63, r"$\rho_S(0\text{--}19)$", "relative susceptibility, ages 0-19"),
    (64, r"$\rho_S(20\text{--}39)$", "relative susceptibility, ages 20-39"),
    (65, r"$\rho_S(40\text{--}59)$", "relative susceptibility, ages 40-59"),
    (66, r"$\rho_S(60+)$", "relative susceptibility, ages 60 or more"),
    (67, r"$p_{\mathrm{NI}}$", "natural immunity rate"),
    (68, r"$p_{\mathrm{V}}$", "vaccination rate"),
    (69, r"$e_{\mathrm{V}}$", "vaccine efficacy"),
)
_OUTCOMES = (
    (195, r"$p_A$", "probability of an infection without symptoms"),
    (
        196,
        r"$1-p_{\mathrm{ICU}}$",
        "probability that a case with symptoms recovers without intensive care",
    ),
    (197, r"$1-p_{\mathrm{D}}$", "probability of recovery in intensive care"),
)
_OTHER = (
    (35, r"$k_\nu$", "shape of the infectiousness distribution (superspreading)"),
    (36, r"$\nu_{\max}$", "cap of the infectiousness draw"),
    (198, "--", "dispersion of the earlier community count (not used)"),
    (199, "--", "earlier community mass events: probability (not used)"),
    (200, "--", "earlier community mass events: size exponent (not used)"),
    (201, "--", "earlier community mass events: smallest size (not used)"),
    (202, "--", "earlier community mass events: largest size (not used)"),
    (203, "--", "earlier community mass events: attack-rate ratio (not used)"),
    (204, r"$\xi$", "exponent of the community contact count"),
    (205, r"$a$", "work group saturation size"),
    (206, r"$k$", "work group size dispersion"),
    (207, r"$\lambda_T$", "mean tracing delay (days)"),
)


def _attack_parameters() -> list[Parameter]:
    """P[70:195]: 25 template values per setting."""
    out = []
    for s, (name, key) in enumerate(zip(SETTINGS, SETTING_KEYS, strict=True)):
        for d in range(25):
            out.append(
                Parameter(
                    70 + 25 * s + d,
                    "attack",
                    f"$a_{{{key}}}({d + 1})$",
                    f"{name} attack-rate template, day {d + 1}",
                )
            )
    return out


def _build() -> list[Parameter]:
    params = _contact_parameters() + _attack_parameters()
    params += [Parameter(i, "course", s, d) for i, s, d in _COURSE + _OUTCOMES]
    params += [Parameter(i, "susceptibility", s, d) for i, s, d in _SUSCEPTIBILITY]
    params += [Parameter(i, "other", s, d) for i, s, d in _OTHER]
    return sorted(params, key=lambda p: p.index)


PARAMETERS = _build()


def best_vector(path: Path) -> np.ndarray:
    """The lowest-cost row of a firefly_best.txt (index, parameters..., cost), as simulated."""
    rows = np.loadtxt(path, ndmin=2)
    return rows[np.argmin(rows[:, -1])][1:-1]


def table_rows(
    main: np.ndarray,
    runs: list[np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    initial: np.ndarray,
) -> list[Row]:
    """One row per parameter.

    Args:
        main: The main result's vector.
        runs: The vectors of every calibration result, the main one included.
        lower: Lower search bounds.
        upper: Upper search bounds.
        initial: The initial population, one firefly per row.

    Raises:
        ValueError: A vector is not 208 long, or the main result lies outside the bounds.
    """
    arrays = [main, lower, upper, *runs] + list(np.atleast_2d(initial))
    if any(np.size(a) != N_PARAMETERS for a in arrays):
        raise ValueError(f"every vector must have the main model's {N_PARAMETERS} parameters")
    outside = np.flatnonzero((main < lower - ROUNDING) | (main > upper + ROUNDING))
    if outside.size:
        raise ValueError(f"the main result lies outside its bounds at P[{outside[0]}]")
    stacked, init = np.vstack(runs), np.atleast_2d(initial)
    return [
        Row(
            p,
            float(main[p.index]),
            float(stacked[:, p.index].min()),
            float(stacked[:, p.index].max()),
            float(init[:, p.index].min()),
            float(init[:, p.index].max()),
            float(lower[p.index]),
            float(upper[p.index]),
        )
        for p in PARAMETERS
    ]


def number(x: float) -> str:
    """Three significant digits as LaTeX; a power of ten below 0.001, whole numbers from 1000."""
    if x == 0:
        return "0"
    if abs(x) < 1e-3:
        mantissa, exponent = f"{x:.2e}".split("e")
        return rf"${mantissa}\times10^{{{int(exponent)}}}$"
    text = f"{x:.3g}"
    if "e" in text:  # 1000 and above
        text = f"{x:.0f}"
    return "$-$" + text[1:] if text.startswith("-") else text


def _interval(lo: float, hi: float) -> str:
    if lo == hi:
        return number(lo)
    # '--' before a minus sign would make an em dash and hide the sign.
    separator = " to " if min(lo, hi) < 0 else "--"
    return f"{number(lo)}{separator}{number(hi)}"


def to_latex(rows: list[Row], caption: str = "", label: str = "") -> str:
    """The rows as a longtable grouped by parameter group, with an optional caption and label."""
    head = (
        r"Index & Symbol & Description & Main result & Five results & Initial & Bounds \\"
        "\n"
        r"\midrule"
    )
    lines = [r"\begin{longtable}{@{}rl>{\raggedright\arraybackslash}p{0.28\textwidth}rlll@{}}"]
    if caption or label:
        lines.append(rf"\caption{{{caption}}}" + (rf"\label{{{label}}}" if label else "") + r" \\")
    lines += [
        r"\toprule",
        head,
        r"\endfirsthead",
        r"\toprule",
        head,
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for group, title in GROUP_TITLES.items():
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for r in (r for r in rows if r.parameter.group == group):
            p = r.parameter
            if r.fixed:
                cells = (number(r.estimate), "fixed", "", "")
            else:
                cells = (
                    number(r.estimate),
                    _interval(r.run_min, r.run_max),
                    _interval(r.initial_min, r.initial_max),
                    _interval(r.lower, r.upper),
                )
            lines.append(
                f"{p.index} & {p.symbol} & {p.description} & " + " & ".join(cells) + r" \\"
            )
    lines.append(r"\end{longtable}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Write the table from the calibration results' files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="the .tex file to write")
    parser.add_argument("--main", type=Path, required=True, help="main result's firefly_best.txt")
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        required=True,
        help="every result's firefly_best.txt, the main one included",
    )
    parser.add_argument("--bounds", type=Path, required=True, help="the runs' bound.txt")
    parser.add_argument(
        "--initial",
        type=Path,
        required=True,
        help="firefly_result_first_initial_guess.txt of the main run",
    )
    parser.add_argument("--caption", default="", help="the table's caption")
    parser.add_argument("--label", default="", help="the table's LaTeX label")
    args = parser.parse_args(argv)
    bounds = np.loadtxt(args.bounds, ndmin=2)
    initial = np.loadtxt(args.initial, ndmin=2)[:, :N_PARAMETERS]
    rows = table_rows(
        best_vector(args.main), [best_vector(r) for r in args.runs], bounds[0], bounds[1], initial
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_latex(rows, args.caption, args.label))


if __name__ == "__main__":
    main()
