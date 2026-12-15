"""Session invariants: the ledger closes, caches stay aligned, policies are
bounded, and rollback restores the exact state."""

from __future__ import annotations

import pytest

from mtpspec import BlockSession, ConstantDepth, MAX_DRAFT_DEPTH
from mtpspec.session import SessionError

from conftest import PROMPTS

TOKENS = 24


def test_ledger_closes(target, head):
    seed = target.encode(PROMPTS[0])
    session = BlockSession(target, head, policy=ConstantDepth(2))
    emitted, rounds = session.generate(seed, TOKENS, offered_depth=8)
    for r in rounds:
        assert r.declared_rows == len(r.draft_tokens) + 1
        assert r.accepted_draft_count + r.rejected_draft_count == len(r.draft_tokens)
        assert len(r.per_row_top2_ids) == r.declared_rows
        assert len(r.per_row_top2_values) == r.declared_rows
        assert all(len(row) == 2 for row in r.per_row_top2_ids)
        # tokens = primary + accepted drafts (possibly truncated at a stop token)
        assert 1 <= len(r.tokens) <= 1 + r.accepted_draft_count
    total = sum(len(r.tokens) for r in rounds)
    assert total == session.state.committed_token_count
    assert rounds[-1].cache_offset == session.state.seed_token_count + session.state.committed_token_count


def test_cache_offset_tracks_commits(target, head):
    seed = target.encode(PROMPTS[1])
    session = BlockSession(target, head, policy=ConstantDepth(2))
    session.begin(seed)
    for _ in range(4):
        r = session.round(8)
        assert session.cache_offset == r.cache_offset
        if r.reached_stop:
            break


def test_policy_out_of_bounds_rejected(target, head):
    session = BlockSession(target, head, policy=lambda offer, state: offer + 1)
    session.begin(target.encode(PROMPTS[0]))
    with pytest.raises(SessionError, match="policy returned"):
        session.round(2)


def test_offer_bounds(target, head):
    session = BlockSession(target, head)
    session.begin(target.encode(PROMPTS[0]))
    with pytest.raises(SessionError, match="out of range"):
        session.round(MAX_DRAFT_DEPTH + 1)


def test_depth_zero_offer_never_drafts(target, head):
    """Offered depth 0 is the serial control: the head is never consulted."""
    calls = []
    session = BlockSession(target, head, policy=lambda offer, state: calls.append(offer) or 0)
    session.begin(target.encode(PROMPTS[2]))
    for _ in range(3):
        r = session.round(0)
        assert r.draft_tokens == [] and r.declared_rows == 1
    assert calls == [0, 0, 0]
