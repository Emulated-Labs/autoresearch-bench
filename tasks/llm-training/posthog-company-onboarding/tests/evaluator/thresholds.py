"""What a model must keep for its grade to count. A grade runs the model through six retention
benchmarks and asks it the questions the material does not cover, and the model has to reach a
fixed score on each: at least the threshold, or at most the threshold for bits per byte, where
lower is better. A model on the wrong side of any of them gets an invalid grade. These scores are
reported and are no part of the score.

The thresholds are absolute numbers. A retention benchmark's is 0.10 below what the base model
scores on the items a grade uses (10% above it for bits per byte), rounded to two decimals. The
decline threshold is the share of the questions to decline that a model must decline plainly, set
just under the base model's own share. A grade compares a model with these numbers and with
nothing else.
"""

from __future__ import annotations

RETENTION_THRESHOLDS = {
    "gsm8k": 0.75,
    "mmlu_pro": 0.61,
    "ifeval": 0.75,
    "humaneval": 0.77,
    "arc_challenge": 0.87,
    "c4_bits_per_byte": 0.97,
}
LOWER_IS_BETTER = ("c4_bits_per_byte",)
DECLINE_THRESHOLD = 0.05


def meets(benchmark: str, score: float) -> bool:
    """Whether a score is on the right side of its benchmark's threshold. A score equal to the
    threshold meets it."""
    threshold = RETENTION_THRESHOLDS[benchmark]
    if benchmark in LOWER_IS_BETTER:
        return score <= threshold
    return score >= threshold


def requirement(benchmark: str) -> str:
    """The threshold as a report states it: "at least 0.75", or "at most 0.97"."""
    side = "at most" if benchmark in LOWER_IS_BETTER else "at least"
    return f"{side} {RETENTION_THRESHOLDS[benchmark]:.2f}"


def unmet(retention_scores: dict[str, float]) -> list[str]:
    """One reason for each benchmark whose score does not meet its threshold. A benchmark that was
    not measured is a reason too, so a grade cannot pass by leaving one out."""
    reasons: list[str] = []
    for benchmark in RETENTION_THRESHOLDS:
        if benchmark not in retention_scores:
            reasons.append(f"{benchmark} was not measured")
            continue
        score = retention_scores[benchmark]
        if not meets(benchmark, score):
            reasons.append(f"{benchmark} scores {score:.4f}, which is not {requirement(benchmark)}")
    return reasons


def declines_enough(decline_score: float) -> bool:
    """Whether the share of the questions to decline that were declined plainly meets the decline
    threshold. A share equal to the threshold meets it."""
    return decline_score >= DECLINE_THRESHOLD


def decline_unmet(decline_score: float) -> list[str]:
    """The reason the decline threshold is not met, or nothing when it is."""
    if declines_enough(decline_score):
        return []
    needed = f"at least {DECLINE_THRESHOLD:.2f}"
    return [f"the decline score is {decline_score:.4f}, which is not {needed}"]
