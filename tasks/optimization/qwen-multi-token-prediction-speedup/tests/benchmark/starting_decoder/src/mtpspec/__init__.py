"""mtpspec: exact speculative decoding for Qwen3.5 with its native MTP head.

Public surface:

    TargetModel   load the backbone; serial greedy decode; forward with hidden
    MTPHead       the multi-token-prediction head (drafts from backbone hidden)
    BlockSession  one draft -> verify -> accept -> rollback round at a time
    policies      how many tokens to draft each round
    manifest      declaring/loading a replacement head from mtp_head/
"""

from .model import TargetModel, configure_torch
from .head import MTPHead
from .session import BlockSession, RoundResult, SessionState, MAX_DRAFT_DEPTH
from .policy import DraftPolicy, ConstantDepth, PolicyState
from .exactness import check_self_consistency, golden_from_serial, near_tie_gap, bf16_ulp

__all__ = [
    "TargetModel",
    "configure_torch",
    "MTPHead",
    "BlockSession",
    "RoundResult",
    "SessionState",
    "MAX_DRAFT_DEPTH",
    "DraftPolicy",
    "ConstantDepth",
    "PolicyState",
    "check_self_consistency",
    "golden_from_serial",
    "near_tie_gap",
    "bf16_ulp",
]

__version__ = "0.1.0"
