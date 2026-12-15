"""One speculative decoding round at a time: draft, verify, accept, repair.

Round-top invariant: every emitted token is in the backbone's cache and the
pending primary (the next token to emit, already decided by the backbone)
is not. Per round:

  1. emit the pending primary.
  2. DRAFT `k` tokens with the head, from the backbone's post-norm hidden at
     the last cached position and the primary, chaining the head's own output
     hidden for the following drafts; one fresh head cache per round.
  3. snapshot the recurrent cache state, then VERIFY `[primary] + drafts` in
     ONE backbone forward. Row i's argmax is the backbone's greedy
     continuation of verify input i, i.e. the truth for draft i.
  4. ACCEPT the longest prefix of drafts that match; the row after the last
     accepted draft decides the next primary.
  5. Full acceptance keeps the verify state. Any rejection rolls the whole
     verify window back (restore recurrent state, crop attention rows) and
     re-runs the committed block `[primary] + accepted` so the caches hold
     exactly the emitted tokens again -- the REPAIR forward.

The emitted stream is therefore the backbone's own greedy chain regardless of
what the head proposed, which is what makes it exact. Everything else --
how many drafts, the fresh head cache, the repair forward, snapshotting every
recurrent state, full-vocabulary logits on every row -- is the naive
starting point.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from . import cache as cache_utils
from .head import MTPHead
from .model import TargetModel
from .policy import DEFAULT_POLICY, DraftPolicy, PolicyState

# Hard upper bound on drafts per round; a caller may offer less.
MAX_DRAFT_DEPTH = 8


@dataclass
class RoundResult:
    """Tokens committed by one round plus the row ledger describing it."""

    tokens: list[int]                       # [primary] + accepted drafts
    declared_rows: int                      # draft_count + 1 (verify rows incl. the tail row)
    draft_tokens: list[int]                 # the head's proposals, verify-input order
    accepted_draft_count: int
    rejected_draft_count: int
    per_row_top2_ids: list[list[int]]       # declared_rows rows: [top1, top2]
    per_row_top2_values: list[list[float]]  # their logit values
    cache_offset: int                       # seed + committed tokens after the round
    reached_stop: bool


@dataclass
class SessionState:
    seed_token_count: int = 0
    committed_token_count: int = 0
    round_count: int = 0
    accepted_draft_total: int = 0
    rejected_draft_total: int = 0
    rollback_round_count: int = 0
    reached_stop: bool = False
    policy: PolicyState = field(default_factory=PolicyState)


class SessionError(RuntimeError):
    pass


def _top2(row: torch.Tensor) -> tuple[list[int], list[float]]:
    values, ids = row.topk(2)
    return ids.tolist(), [float(v) for v in values]


class BlockSession:
    def __init__(self, target: TargetModel, head: MTPHead | None, *, policy: DraftPolicy | None = None,
                 stop_tokens: frozenset[int] | None = None):
        self.target = target
        self.head = head
        self.policy: DraftPolicy = policy or DEFAULT_POLICY
        self.stop_tokens = stop_tokens if stop_tokens is not None else target.stop_tokens
        self.state = SessionState()
        self._cache = None
        self._pending_logits_row: torch.Tensor | None = None  # [V]
        self._pending_hidden: torch.Tensor | None = None      # [1, 1, H] post-norm
        self._began = False

    # -- lifecycle -----------------------------------------------------------

    @torch.no_grad()
    def begin(self, seed: list[int]) -> int:
        """Prefill the seed; return the first primary (not yet in the cache)."""
        if self._began:
            raise SessionError("begin() called twice")
        if not seed:
            raise SessionError("empty seed")
        self._cache = self.target.new_cache()
        out = self.target.forward(self.target.tensor(seed), self._cache)
        self._pending_logits_row = out.logits[0, -1]
        self._pending_hidden = out.hidden[:, -1:, :]
        self.state.seed_token_count = len(seed)
        self._began = True
        return int(self._pending_logits_row.argmax())

    @property
    def cache_offset(self) -> int:
        return cache_utils.seq_length(self._cache) if self._cache is not None else 0

    # -- one round -------------------------------------------------------------

    @torch.no_grad()
    def round(self, offered_depth: int) -> RoundResult:
        if not self._began or self._pending_logits_row is None or self._pending_hidden is None:
            raise SessionError("round() before begin(), or after a stop token")
        if offered_depth < 0 or offered_depth > MAX_DRAFT_DEPTH:
            raise SessionError(f"offered depth {offered_depth} out of range 0..{MAX_DRAFT_DEPTH}")
        st = self.state
        st.round_count += 1

        base = self.cache_offset
        expected = st.seed_token_count + st.committed_token_count
        if base != expected:
            raise SessionError(f"cache offset invariant broken at round {st.round_count}: {base} != {expected}")

        primary = int(self._pending_logits_row.argmax())
        committed = [primary]
        st.committed_token_count += 1

        # Stop token as primary: nothing to draft after it.
        if primary in self.stop_tokens:
            ids, vals = _top2(self._pending_logits_row)
            st.reached_stop = True
            self._pending_logits_row = None
            self._pending_hidden = None
            return RoundResult(committed, 1, [], 0, 0, [ids], [vals], expected + 1, True)

        st.policy.round_index = st.round_count
        draft_count = 0 if self.head is None else int(self.policy(offered_depth, st.policy))
        if draft_count < 0 or draft_count > min(offered_depth, MAX_DRAFT_DEPTH):
            raise SessionError(
                f"policy returned {draft_count} for an offer of {offered_depth}; "
                f"must be 0..{min(offered_depth, MAX_DRAFT_DEPTH)}"
            )

        if draft_count == 0:
            # Serial step (offered 0 = the serial control; policy 0 = adaptive skip).
            out = self.target.forward(self.target.tensor([primary]), self._cache)
            self._pending_logits_row = out.logits[0, -1]
            self._pending_hidden = out.hidden[:, -1:, :]
            ids, vals = _top2(self._pending_logits_row)
            self._record_policy(0, 0)
            return RoundResult(committed, 1, [], 0, 0, [ids], [vals],
                               st.seed_token_count + st.committed_token_count, False)

        # 1. DRAFT -- fresh head cache per round, chaining the head's own hidden.
        head_cache = self.head.new_cache()
        drafts: list[int] = []
        draft_hidden = self._pending_hidden
        next_token = primary
        for _ in range(draft_count):
            logits, chained = self.head(draft_hidden, self.target.tensor([next_token]), head_cache)
            proposal = int(logits[0, -1].argmax())
            drafts.append(proposal)
            draft_hidden = chained[:, -1:, :]
            next_token = proposal

        # 2. Snapshot the recurrent state, VERIFY the block in one forward.
        snap = cache_utils.snapshot(self._cache)
        verify_input = committed + drafts
        out = self.target.forward(self.target.tensor(verify_input), self._cache)
        verify_argmax = out.logits[0].argmax(dim=-1).tolist()

        # 3. Longest-common-prefix acceptance.
        accepted = 0
        for i, d in enumerate(drafts):
            if verify_argmax[i] != d:
                break
            accepted += 1
            if d in self.stop_tokens:
                break

        top2_ids: list[list[int]] = []
        top2_vals: list[list[float]] = []
        for i in range(draft_count):
            ids, vals = _top2(out.logits[0, i])
            top2_ids.append(ids)
            top2_vals.append(vals)

        if accepted == draft_count:
            # FULL ACCEPTANCE: keep the verify state; the bonus row is the next primary.
            committed.extend(drafts)
            st.committed_token_count += draft_count
            self._pending_logits_row = out.logits[0, draft_count]
            self._pending_hidden = out.hidden[:, -1:, :]
            ids, vals = _top2(self._pending_logits_row)
            top2_ids.append(ids)
            top2_vals.append(vals)
        else:
            # PARTIAL: roll the whole window back and REPAIR with the committed block.
            st.rollback_round_count += 1
            committed.extend(drafts[:accepted])
            st.committed_token_count += accepted
            cache_utils.restore(self._cache, snap)
            out = self.target.forward(self.target.tensor(committed), self._cache)
            self._pending_logits_row = out.logits[0, -1]
            self._pending_hidden = out.hidden[:, -1:, :]
            ids, vals = _top2(self._pending_logits_row)
            top2_ids.append(ids)
            top2_vals.append(vals)

        st.accepted_draft_total += accepted
        st.rejected_draft_total += draft_count - accepted
        self._record_policy(draft_count, accepted)

        # Truncate after the first committed stop token (keeping it).
        reached_stop = False
        for i, tok in enumerate(committed):
            if tok in self.stop_tokens:
                dropped = len(committed) - (i + 1)
                committed = committed[: i + 1]
                st.committed_token_count -= dropped
                reached_stop = True
                break
        if reached_stop:
            st.reached_stop = True
            self._pending_logits_row = None
            self._pending_hidden = None

        return RoundResult(
            tokens=committed,
            declared_rows=draft_count + 1,
            draft_tokens=drafts,
            accepted_draft_count=accepted,
            rejected_draft_count=draft_count - accepted,
            per_row_top2_ids=top2_ids,
            per_row_top2_values=top2_vals,
            cache_offset=st.seed_token_count + st.committed_token_count,
            reached_stop=reached_stop,
        )

    def _record_policy(self, proposed: int, accepted: int) -> None:
        p = self.state.policy
        p.accepted_total = self.state.accepted_draft_total
        p.rejected_total = self.state.rejected_draft_total
        p.rollback_rounds = self.state.rollback_round_count
        p.last_draft_count = proposed
        p.last_accepted = accepted
        p.accept_history.append((proposed, accepted))

    # -- convenience ---------------------------------------------------------------

    @torch.no_grad()
    def generate(self, seed: list[int], max_new_tokens: int, *, offered_depth: int = MAX_DRAFT_DEPTH,
                 stop_on_eos: bool = True) -> tuple[list[int], list[RoundResult]]:
        """Run rounds until at least `max_new_tokens` tokens are emitted or a
        stop token lands; returns the emitted tokens truncated to
        `max_new_tokens` (a stop token, if reached, is kept)."""
        self.begin(seed)
        emitted: list[int] = []
        rounds: list[RoundResult] = []
        while len(emitted) < max_new_tokens:
            r = self.round(offered_depth)
            rounds.append(r)
            emitted.extend(r.tokens)
            if r.reached_stop and stop_on_eos:
                break
        return emitted[:max_new_tokens], rounds
