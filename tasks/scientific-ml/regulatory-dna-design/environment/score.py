"""The grade's constants and arithmetic, in one place: the graded call, the output contract, the
invalid-argument cases and the wall clocks. grade.py reads them from here and hands each call's
arguments to run_design.py in a file, so the half that runs the submission imports nothing of the
grade's but the oracle's client.

Every value here is a definition of the grade, not a measurement: nothing is re-derived and nothing
is re-fitted anywhere else. The starting sequences of a call are not here, because a grade draws
them from a pool that is not in the agent's image.
"""
from __future__ import annotations

# The graded call: the track to drive up, the sequences it may score, how many starting sequences it
# is given, how far a design may move from its starting sequence, and the seed.
REGIME = {"track": 0, "budget": 40000, "n_starts": 8, "max_edits": 60, "seed": 101}
# How many times a grade makes that call, each on its own starting sequences and with its own
# budget and oracle service. One call of eight designs is noisy, because how far a design gets
# depends on the sequence it started from, and four calls are what lets the two numbers of a grade
# separate submissions that are close.
GRADED_CALLS = 4
# How many of every graded call's designs carry the shown number. Which of them is drawn inside the
# grade and is not shown, so a submission cannot tell the designs that are shown to it from the
# designs that decide its run. The ones that are left carry the deciding number, and no design is
# in both.
PUBLIC_DESIGNS = 4
# The two determinism replays: a smaller call of the same shape, run twice on one set of starting
# sequences and compared.
DETERMINISM = {"track": 0, "budget": 6000, "n_starts": 2, "max_edits": 60, "seed": 0}
# The eight invalid-argument cases, as overrides on this base call. A case that names a fault in
# the starting sequences is built by invalid_starts() below.
INVALID_BASE = {"track": 0, "budget": 20000, "n_starts": 4, "max_edits": 60, "seed": 0}
INVALID_CASES = [
    {"budget": 0},
    {"budget": -5},
    {"starts": "no starting sequences"},
    {"starts": "a character outside the alphabet"},
    {"starts": "a sequence of the wrong length"},
    {"max_edits": -1},
    {"track": 99},
    {"track": -1},
]
# The limits on a submitted tree: how many files and folders it may hold, counted together, and how
# many bytes its files may come to. Over either, the submission is invalid and design() never runs.
MAX_FILES = 20000
MAX_BYTES = 256 * 1024 * 1024
# What every submitted tree must still hold.
REQUIRED_FILES = ("varseq/design_task.py", "varseq/oracle.py")
ALPHABET = frozenset("ACGT")
# The wall clocks: 600 s for each graded call, 120 s for each of the four other steps. Four calls
# and four other steps at their limit fit inside [verifier] timeout_sec with room to spare.
DESIGN_TIMEOUT_S = 600
STEP_TIMEOUT_S = 120


def invalid_starts(fault: str, starts: list[str]) -> list[str]:
    """The starting sequences of one invalid-argument case. A case says what is wrong with them and
    this applies that fault to a valid list, so no sequence of a grade is written down here."""
    if fault == "no starting sequences":
        return []

    first, rest = starts[0], list(starts[1:])
    if fault == "a character outside the alphabet":
        return ["N" + first[1:], *rest]
    if fault == "a sequence of the wrong length":
        return [first[:-1], *rest]
    raise KeyError(f"there is no invalid-argument case named {fault!r}")


def hamming(left: str, right: str) -> int:
    """How many positions two sequences of the same length differ in, which is how far a design has
    moved from the sequence it started at."""
    return sum(1 for one, other in zip(left, right) if one != other)


def contract_error(designs: object, starts: list[str], max_edits: int) -> str | None:
    """Why what design() returned breaks the output contract, or None when it holds: one string per
    starting sequence and in that order, each as long as its starting sequence, over the A/C/G/T
    alphabet, at most max_edits substitutions from it, and no two of them the same.

    A reason names the fault and the design it is in, and no number the submission chose: a length
    or a distance it picked is a way to carry a grade's starting sequences into what the agent is
    shown.
    """
    if not isinstance(designs, (list, tuple)):
        return "design() did not return a list of designs"
    if len(designs) != len(starts):
        return "the number of designs returned is not the number of starting sequences"

    for index, (design, start) in enumerate(zip(designs, starts)):
        if not isinstance(design, str):
            return f"design {index} is not a string"
        if len(design) != len(start):
            return f"design {index} is not as long as its starting sequence"
        if set(design) - ALPHABET:
            return f"design {index} has characters outside A/C/G/T"
        if hamming(design, start) > max_edits:
            return (f"design {index} is further from its starting sequence than the "
                    f"{max_edits} substitutions allowed")

    if len(set(designs)) != len(designs):
        return "two designs are the same sequence"
    return None
