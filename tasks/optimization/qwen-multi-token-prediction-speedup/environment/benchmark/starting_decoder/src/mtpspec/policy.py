"""Draft policy: how many tokens the head proposes each round.

The session calls `policy(offered_depth, state)` once per round and drafts
that many tokens (clamped to `0 ... min(offered_depth, MAX_DRAFT_DEPTH)`).
Returning 0 is allowed and costs exactly one serial step. `state` carries
the session's own history so adaptive schedules can be written without
touching the session; the policy is never told how many tokens remain in a
generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class PolicyState:
    """Read-only view of the session history handed to the policy."""

    round_index: int = 0            # 1-based index of the round being planned
    accepted_total: int = 0         # drafts accepted so far
    rejected_total: int = 0         # drafts rejected so far
    rollback_rounds: int = 0        # rounds that ended in a partial acceptance
    last_draft_count: int = 0       # drafts proposed in the previous round
    last_accepted: int = 0          # drafts accepted in the previous round
    accept_history: list[tuple[int, int]] = field(default_factory=list)  # (proposed, accepted) per round


class DraftPolicy(Protocol):
    def __call__(self, offered_depth: int, state: PolicyState) -> int: ...


@dataclass(frozen=True)
class ConstantDepth:
    """Draft the same number of tokens every round (the shipped schedule)."""

    depth: int = 1

    def __call__(self, offered_depth: int, state: PolicyState) -> int:
        return max(0, min(offered_depth, self.depth))


DEFAULT_POLICY: DraftPolicy = ConstantDepth(1)
