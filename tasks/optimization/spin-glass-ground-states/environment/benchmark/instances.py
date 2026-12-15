"""The instances a grade draws, the text a solver reads, and the energy of the spins it returns.

An instance is a three-dimensional Edwards-Anderson spin glass with +-1 couplings: Ising spins on
an L x L x L cubic lattice with periodic boundaries, and one coupling J on each of its 3 L^3
nearest-neighbour bonds. Exactly half of the couplings are +1 and the other half -1 (3 L^3 is
even for even L), in an order shuffled from the instance's seed.

Site (x, y, z), with 0 <= x, y, z < L, has index i = x + L y + L^2 z. Bond d of site i (d = 0, 1, 2
for x, y, z) joins it to the site one step further along axis d, wrapping at L. The energy of
spins s (each +1 or -1) is

    H(s) = - sum_i sum_d J[d][i] s_i s_(i + step d)

and its energy per spin H(s) / L^3. A grade's score is the mean energy per spin over its instances.
"""
from __future__ import annotations

import random

# The sizes a grade draws and the wall-clock seconds a solver has for each.
SIZES = ((24, 4.0), (28, 6.0), (32, 8.0))
# Instances of each size in a grade.
PER_SIZE = 16
# The most bytes of standard output a call's spins may take.
MAX_OUTPUT = 1024**2


class BadSpins(ValueError):
    """What a solver printed is not one spin of +1 or -1 for each site."""


def draw(size: int, seed: int) -> list[int]:
    """The 3 L^3 couplings of the instance of this size and seed: the x bonds of every site in
    index order, then the y bonds, then the z bonds."""
    bonds = 3 * size**3
    couplings = [1] * (bonds // 2) + [-1] * (bonds - bonds // 2)
    random.Random(seed).shuffle(couplings)
    return couplings


def instance_text(size: int, couplings: list[int], seconds: float) -> bytes:
    """What a solver reads on its standard input: a line with L and its seconds, then the x, y and
    z couplings, one line each, L^3 values of 1 or -1 separated by single spaces."""
    sites = size**3
    lines = ["%d %g" % (size, seconds)]
    for axis in range(3):
        lines.append(" ".join(str(value) for value in couplings[axis * sites:(axis + 1) * sites]))
    return ("\n".join(lines) + "\n").encode()


def parse_spins(raw: bytes, sites: int) -> list[int]:
    """The spins in what a solver printed: exactly `sites` values, each 1, +1 or -1, separated by
    whitespace (spaces, tabs or newlines), and nothing else."""
    try:
        tokens = raw.decode("ascii").split()
    except UnicodeDecodeError as exc:
        raise BadSpins("the output is not ASCII text") from exc
    if len(tokens) != sites:
        raise BadSpins("the output has %d values, not %d" % (len(tokens), sites))
    values = {"1": 1, "+1": 1, "-1": -1}
    spins = []
    for index, token in enumerate(tokens):
        if token not in values:
            raise BadSpins("value %d is %r, not 1, +1 or -1" % (index, token[:20]))
        spins.append(values[token])
    return spins


def energy(size: int, couplings: list[int], spins: list[int]) -> int:
    """H(s), an integer, computed here from the couplings and the spins alone."""
    sites = size**3
    if len(spins) != sites or len(couplings) != 3 * sites:
        raise ValueError("wrong number of spins or couplings")
    total = 0
    for z in range(size):
        for y in range(size):
            for x in range(size):
                i = x + size * (y + size * z)
                neighbours = (
                    (x + 1) % size + size * (y + size * z),
                    x + size * ((y + 1) % size + size * z),
                    x + size * (y + size * ((z + 1) % size)),
                )
                for axis, j in enumerate(neighbours):
                    total -= couplings[axis * sites + i] * spins[i] * spins[j]
    return total
