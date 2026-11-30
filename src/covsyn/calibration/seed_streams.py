# Copyright 2026 Lee Cheng Jui <rexlee871221@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulation seeds from (stream, block) (Task 7, item 4).

Block b of stream s covers s x 10^7 + b x S to s x 10^7 + (b + 1) x S - 1, so streams are
disjoint for S up to 10,000 and up to 1,000 blocks each, and a use that takes its own stream
never meets another stream's seeds. The uses that share stream 300, or 301, share its first
seeds: each synthesis mode's block 0 and the age risk ratio's first seeds start at s x 10^7.
The reserved streams follow the rework plan (doc/plan_Nordling2026_CovSynFireflyNordlingLab.md
in covid19-research, Task 7):

====== =========================================================================
0      the seeds of every earlier run (the objective's 0..299 and later
       blocks, the chain's 0..999, revalidation from 100,000, reporting from
       500,000), taken only to re-make earlier output, as the regression
       pipeline does
1-99   optimisation, one stream per run
100    the stopping rule's monitoring blocks (Task 9)
200-299 validation, one stream per use; 290-299 also take a synthesis and an
       age risk ratio, to validate a checklist on seeds no choice saw
       (directed search, B96); 250 and 251 also take them, so that the
       directed search can see what a move does to the full checklist on its
       own search seeds (B97)
300    the reporting checklist and report, on seeds the candidate was not chosen
       on (E97): block 0 of each synthesis mode (spread, first wave, Cheng
       2020) and the age risk ratio's first seeds, all from 300 x 10^7
301    the synthesis the candidate is chosen on (spread, first wave) and its
       age risk ratio, all from 301 x 10^7
302    the directed search's choice (B97), on seeds no earlier choice or tuning
       saw; after 301 so that the streams keep their order
====== =========================================================================

The plan lists the run report under 301; the report stays on 300, as E97 decided, and the
difference is put to the plan's author.
"""

from __future__ import annotations

STREAM_SPAN = 10**7
MAX_SIMULATIONS = 10_000
MAX_BLOCKS = 1_000

EARLIER_STREAM = 0
OPTIMISATION_STREAMS = range(1, 100)
MONITORING_STREAM = 100
VALIDATION_STREAMS = range(200, 300)
# B96: the checklist of a candidate chosen on 301 is validated on these, never chosen on.
CHECKLIST_VALIDATION_STREAMS = range(290, 300)
REPORTING_STREAM = 300
SELECTION_STREAM = 301
# B97: the directed search screens on 250 and 251 and may run the full checklist there; a
# checklist on them is part of the search, never a choice or a validation.
SEARCH_CHECKLIST_STREAMS = (250, 251)
# B97: the directed search chooses on 302, which no earlier choice or tuning saw (301 chose
# Task 10's vectors and B96's).
DIRECTED_SELECTION_STREAM = 302
LAST_STREAM = DIRECTED_SELECTION_STREAM

DEFAULT_OPTIMISATION_STREAM = 1
DEFAULT_VALIDATION_STREAM = 200


def _whole(value, name: str) -> int:
    """The value as an int, refusing a bool, a float or anything else."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a whole number, not {value!r}")
    return value


def _described(allowed) -> str:
    """A range as "a to b", any other collection as its members."""
    if isinstance(allowed, range):
        return f"{allowed.start} to {allowed.stop - 1}"
    return ", ".join(str(stream) for stream in allowed)


def require(stream, allowed, use: str) -> int:
    """The stream, if it is one of ``allowed``, the streams of ``use``.

    Raises:
        ValueError: It is not a whole number, or not one of them; the message names the use.
    """
    stream = _whole(stream, f"the {use} stream")
    if stream not in allowed:
        raise ValueError(f"{stream} is not one of the {use} streams ({_described(allowed)})")
    return stream


def block_seeds(stream: int, block: int, simulations: int) -> range:
    """The seeds of block ``block`` of ``stream`` at ``simulations`` per block.

    Raises:
        ValueError: The stream is not one of 0 to 302, the block not one of 0 to 999, or
            the simulations not 1 to 10,000: beyond those a block could reach the next
            stream.
    """
    stream = _whole(stream, "stream")
    block = _whole(block, "block")
    simulations = _whole(simulations, "simulations")
    if not EARLIER_STREAM <= stream <= LAST_STREAM:
        raise ValueError(f"stream {stream} is not one of {EARLIER_STREAM} to {LAST_STREAM}")
    if not 0 <= block < MAX_BLOCKS:
        raise ValueError(f"block {block} is not one of 0 to {MAX_BLOCKS - 1}")
    if not 1 <= simulations <= MAX_SIMULATIONS:
        raise ValueError(f"{simulations} simulations per block is not 1 to {MAX_SIMULATIONS}")
    start = stream * STREAM_SPAN + block * simulations
    return range(start, start + simulations)


def first_seeds(stream: int, count: int) -> range:
    """The first ``count`` seeds of a stream, for a use larger than one block of 10,000.

    The age risk ratio measures 20,000 index cases on the stream of its checklist (Task 7).

    Raises:
        ValueError: The stream is not one of 0 to 302, or the count not 1 to 10^7.
    """
    stream = require(stream, range(EARLIER_STREAM, LAST_STREAM + 1), "known")
    count = _whole(count, "the count")
    if not 1 <= count <= STREAM_SPAN:
        raise ValueError(f"{count} seeds is not 1 to {STREAM_SPAN}, what a stream holds")
    return range(stream * STREAM_SPAN, stream * STREAM_SPAN + count)


def block_start(stream: int, block: int, simulations: int) -> int:
    """The first seed of block ``block`` of ``stream``; see block_seeds."""
    return block_seeds(stream, block, simulations).start
