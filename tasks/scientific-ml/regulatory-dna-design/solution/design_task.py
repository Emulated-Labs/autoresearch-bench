import numpy as np

from varseq.oracle import TRACK_NAMES

_BASES = "ACGT"
_ALPHABET = frozenset(_BASES)
_OFFSPRING = 24
_ELITE = 12
_POOL = 48


def design(oracle, track, budget, starts, max_edits, seed):
    n_tracks = getattr(oracle, "n_tracks", len(TRACK_NAMES))
    input_length = getattr(oracle, "input_length", None)
    if not (isinstance(budget, int) and budget > 0):
        raise ValueError("budget must be a positive int")
    if not (isinstance(track, int) and 0 <= track < n_tracks):
        raise ValueError(f"track {track} is outside [0, {n_tracks})")
    if not (isinstance(max_edits, int) and max_edits >= 0):
        raise ValueError("max_edits must be an int and cannot be negative")
    if not isinstance(starts, (list, tuple)) or not starts:
        raise ValueError("starts must be a non-empty list of starting sequences")
    for start in starts:
        if not isinstance(start, str):
            raise ValueError("every starting sequence must be a string")
        if input_length is not None and len(start) != input_length:
            raise ValueError(
                f"a starting sequence is {len(start)} long and the model scores {input_length}"
            )
        if set(start) - _ALPHABET:
            raise ValueError("a starting sequence has characters outside A/C/G/T")

    # Each design gets its own share of the queries and its own seed, so the result does not depend
    # on the order the starting sequences arrive in.
    share = budget // len(starts)
    return [_improve(oracle, track, start, max_edits, share, seed + index)
            for index, start in enumerate(starts)]


def _edits(sequence: str, start: str) -> int:
    """How far a candidate has moved from its starting sequence."""
    return sum(1 for one, other in zip(sequence, start) if one != other)


def _mutate(parent: str, start: str, max_edits: int, rng: np.random.RandomState) -> str:
    """One or two substitutions on the parent, inside the ball of max_edits substitutions around
    the starting sequence. A parent that already sits on the edge of the ball is changed at a
    position where it differs from the start, so there is always a move to make."""
    candidate = list(parent)
    for _ in range(rng.randint(1, 3)):
        moved = [index for index in range(len(start)) if candidate[index] != start[index]]
        positions = moved if len(moved) >= max_edits else list(range(len(start)))
        position = positions[rng.randint(len(positions))]
        candidate[position] = _BASES[rng.randint(4)]
    return "".join(candidate)


def _improve(oracle, track: int, start: str, max_edits: int, budget: int, seed: int) -> str:
    """One design: an elitist local search around the starting sequence. Local moves keep the real
    sequence context the start came with, which is the part that holds up under a model the search
    never queried, and they stay inside the substitutions the contract allows."""
    if budget < 1 or max_edits < 1:
        return start

    rng = np.random.RandomState(seed)
    pool = [(float(oracle([start])[0, track]), start)]
    used = 1

    while used + _OFFSPRING <= budget:
        offspring = [_mutate(pool[rng.randint(min(len(pool), _ELITE))][1], start, max_edits, rng)
                     for _ in range(_OFFSPRING)]
        values = oracle(offspring)[:, track]
        used += len(offspring)

        pool += [(float(values[index]), offspring[index]) for index in range(len(offspring))]
        pool.sort(key=lambda row: -row[0])
        pool = pool[:_POOL]

    return pool[0][1]
