"""The cases a grade simulates.

The fabrication tolerance is an edge bias from -15 to +15 nm and a film thickness from 215 to 225
nm. The public score is the smallest merit over 45 fixed cases: each band's two edges and its
centre (1305, 1310 and 1315 nm, 1485, 1490 and 1495 nm, 1545, 1550 and 1555 nm), each as drawn
(no bias on the 220 nm film) and at the four corners of the tolerance (a bias of -15 or +15 nm with
a film of 215 or 225 nm).

The private score is the smallest merit over 36 cases that `private` drew once and that only the
grader has: four fabrication draws, one near each corner of the tolerance (an edge bias
between 10 and 15 nm in size, of each sign, with a film between 215 and 217 nm or between 223 and
225 nm, uniform there), where a design's worst cases are, and for each draw nine wavelengths, one
uniform in each third of each band.
"""
from __future__ import annotations

import random

from device import BANDS, FILM_NM

BIAS_RANGE_NM = (-15.0, 15.0)
FILM_RANGE_NM = (215.0, 225.0)
# Where the private draws of bias and of film lie: near each end of the tolerance.
PRIVATE_BIAS_NM = ((-15.0, -10.0), (10.0, 15.0))
PRIVATE_FILM_NM = ((215.0, 217.0), (223.0, 225.0))
PUBLIC_FABRICATION = ((0.0, FILM_NM),) + tuple((bias, film) for bias in BIAS_RANGE_NM for film in FILM_RANGE_NM)


def public() -> list[dict]:
    wavelengths = [w for _, low, high in BANDS for w in (low, (low + high) / 2, high)]
    return [dict(wavelength_nm=w, bias_nm=bias, film_nm=film) for bias, film in PUBLIC_FABRICATION for w in wavelengths]


def private(rng: random.Random) -> list[dict]:
    """The private cases, drawn from `rng`. A grade uses one fixed draw of them, which only the grader has."""
    out = []
    for draw, (biases, films) in enumerate([(PRIVATE_BIAS_NM[0], PRIVATE_FILM_NM[0]),
                                            (PRIVATE_BIAS_NM[0], PRIVATE_FILM_NM[1]),
                                            (PRIVATE_BIAS_NM[1], PRIVATE_FILM_NM[0]),
                                            (PRIVATE_BIAS_NM[1], PRIVATE_FILM_NM[1])]):
        bias, film = rng.uniform(*biases), rng.uniform(*films)
        for _, low, high in BANDS:
            third = (high - low) / 3
            for k in range(3):
                out.append(dict(wavelength_nm=rng.uniform(low + k * third, low + (k + 1) * third),
                                bias_nm=bias, film_nm=film, draw=draw))
    return out
