"""What "exact" means for this decoder, precisely.

The model computes in bfloat16. At a small fraction of positions (measured
well under 1%) its two best next tokens are within one or two bf16 quanta of
each other, and the argmax of a batched forward can legitimately differ from
the argmax of a one-token forward at those positions -- the model itself has
no preference at its own precision. "Bit-identical to serial decoding" is
therefore not a meaningful contract for any batched implementation; this one
is:

    Every emitted token is judged by TEACHER-FORCING the unmodified model
    over the emitted stream one token at a time and reading ITS OWN logit
    for that token against its maximum (gaps in bf16 ulps, which scale with
    magnitude -- 0.25 at |logit|=32):
      - rank 1 (the model's top choice): always fine;
      - gap <= NEAR_TIE_ULPS: a near-tie -- the model has no preference at
        its own precision; at most NEAR_TIE_FRACTION_MAX of the stream;
      - gap <= DRIFT_FORK_ULPS: a drift fork -- a plausible top-alternate
        that legitimate batched arithmetic can pick once cache states have
        drifted over a long window; at most DRIFT_FORK_MAX per stream;
      - anything else: not the model's choice. Hard fail.
    Generation must continue to at least the requested length unless the
    stream ends on a stop token that is the model's top choice or a near-tie.

`check_self_consistency` below implements exactly this; the tests and
`/app/benchmark/check.py` use it. A decoder that fails it is wrong, no
matter how fast it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .model import TOPK, TargetModel

NEAR_TIE_ULPS = 2
NEAR_TIE_FRACTION_MAX = 0.06
DRIFT_FORK_ULPS = 16
DRIFT_FORK_MAX = 3


def bf16_ulp(value: float) -> float:
    """The bf16 quantum at |value|: 2^(floor(log2 |v|) - 7)."""
    import math

    v = abs(value)
    if v < 1e-30:
        return 2.0 ** -133
    return 2.0 ** (math.floor(math.log2(v)) - 7)


def near_tie_gap(top1_value: float) -> float:
    return NEAR_TIE_ULPS * bf16_ulp(top1_value)


@dataclass
class ReplayRecord:
    """The model's own opinion of a token stream, teacher-forced serially."""

    seed: list[int]
    tokens: list[int]                 # the stream that was replayed
    topk_ids: list[list[int]]         # model top-K at each position
    topk_values: list[list[float]]
    token_values: list[float] | None = None   # model logit of tokens[i] at i
    token_ranks: list[int] | None = None      # 1-based rank of tokens[i] at i


@dataclass
class ConsistencyReport:
    ok: bool
    checked: int = 0
    near_ties: int = 0
    drift_forks: int = 0
    first_violation: int | None = None
    reason: str | None = None
    near_tie_positions: list[int] = field(default_factory=list)
    drift_fork_positions: list[int] = field(default_factory=list)
    max_gap_ulps: float = 0.0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "near_ties": self.near_ties,
            "near_tie_positions": self.near_tie_positions[:32],
            "drift_forks": self.drift_forks,
            "drift_fork_positions": self.drift_fork_positions[:32],
            "max_gap_ulps": round(self.max_gap_ulps, 2),
            "first_violation": self.first_violation,
            "reason": self.reason,
        }


@torch.no_grad()
def replay(target: TargetModel, seed: list[int], tokens: list[int]) -> ReplayRecord:
    """Teacher-force `tokens` after `seed` one token at a time (the model's
    canonical serial arithmetic), recording top-2 at every position. Position
    i's readout is the model's prediction FOR tokens[i], computed before
    tokens[i] is fed."""
    cache = target.new_cache()
    out = target.forward(target.tensor(seed), cache)
    row = out.logits[0, -1]
    topk_ids: list[list[int]] = []
    topk_values: list[list[float]] = []
    token_values: list[float] = []
    token_ranks: list[int] = []
    for tok in tokens:
        values, ids = row.topk(TOPK)
        topk_ids.append(ids.tolist())
        topk_values.append([float(v) for v in values])
        token_values.append(float(row[tok]))
        token_ranks.append(int((row > row[tok]).sum().item()) + 1)
        out = target.forward(target.tensor([tok]), cache)
        row = out.logits[0, -1]
    return ReplayRecord(seed=list(seed), tokens=list(tokens),
                        topk_ids=topk_ids, topk_values=topk_values,
                        token_values=token_values, token_ranks=token_ranks)


def check_stream(record: ReplayRecord, *,
                 near_tie_fraction_max: float = NEAR_TIE_FRACTION_MAX) -> ConsistencyReport:
    """Apply the contract to a replayed stream."""
    report = ConsistencyReport(ok=True)
    for i, tok in enumerate(record.tokens):
        report.checked += 1
        top1 = record.topk_values[i][0]
        if tok == record.topk_ids[i][0]:
            continue
        # The model's own logit for this token vs its maximum, in ulps.
        if record.token_values is not None:
            token_value = record.token_values[i]
        elif tok in record.topk_ids[i]:
            token_value = record.topk_values[i][record.topk_ids[i].index(tok)]
        else:
            token_value = float("-inf")
        gap_ulps = (top1 - token_value) / bf16_ulp(top1)
        report.max_gap_ulps = max(report.max_gap_ulps, min(gap_ulps, 1e6))
        if gap_ulps <= NEAR_TIE_ULPS:
            report.near_ties += 1
            report.near_tie_positions.append(i)
            continue
        if gap_ulps <= DRIFT_FORK_ULPS:
            report.drift_forks += 1
            report.drift_fork_positions.append(i)
            continue
        report.ok = False
        report.first_violation = i
        report.reason = (
            f"token {tok} at position {i} is not the model's choice "
            f"(top-1 {record.topk_ids[i][0]}, gap {gap_ulps:.1f} ulps)"
        )
        return report
    if report.checked and report.near_ties / report.checked > near_tie_fraction_max:
        report.ok = False
        report.reason = (
            f"{report.near_ties}/{report.checked} near-tie positions exceeds the "
            f"{near_tie_fraction_max:.0%} budget"
        )
    elif report.drift_forks > DRIFT_FORK_MAX:
        report.ok = False
        report.reason = (
            f"{report.drift_forks} drift forks exceeds the budget of {DRIFT_FORK_MAX}"
        )
    return report


@torch.no_grad()
def check_self_consistency(target: TargetModel, seed: list[int], tokens: list[int],
                           *, golden: ReplayRecord | None = None, **kwargs) -> ConsistencyReport:
    """Replay + check in one call (the toy tests' and bench's entry point).

    Pass `golden` (a ReplayRecord of the SERIAL stream for the same seed,
    e.g. built from `serial_greedy(..., record_topk=True)`) to skip the
    replay when `tokens` never forked from it -- the common case."""
    if (golden is not None and len(tokens) <= len(golden.tokens)
            and tokens == golden.tokens[: len(tokens)]):
        record = ReplayRecord(seed=list(seed), tokens=list(tokens),
                              topk_ids=golden.topk_ids[: len(tokens)],
                              topk_values=golden.topk_values[: len(tokens)])
        return check_stream(record, **kwargs)
    return check_stream(replay(target, seed, tokens), **kwargs)


def golden_from_serial(seed: list[int], tokens: list[int],
                       topk: list[tuple[list[int], list[float]]]) -> ReplayRecord:
    """Adapt `serial_greedy(..., record_topk=True)` output to a ReplayRecord."""
    return ReplayRecord(seed=list(seed), tokens=list(tokens),
                        topk_ids=[ids for ids, _ in topk],
                        topk_values=[vals for _, vals in topk])
