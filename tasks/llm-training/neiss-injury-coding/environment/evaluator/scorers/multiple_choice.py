"""Lettered multiple-choice questions: loading, prompts, scoring and aggregation, written for
MMLU-Pro and used for ARC-Challenge too. Nothing in this file touches a model.

A set is a plain fixed-seed sample of a benchmark's test split at a pinned revision: MMLU-Pro,
whose questions come from fourteen categories (biology, business, chemistry, computer science,
economics, engineering, health, history, law, math, other, philosophy, physics, psychology), or
ARC-Challenge, which has one. An MMLU-Pro question carries up to ten options, lettered A
upwards, and a few carry fewer: the letter count of an item is the number of options the source
publishes for it, kept as published rather than padded.

The options of every item are in the order the source publishes them, and so is the gold letter.
Nothing here shuffles anything.

The prompt is the question, then the options one per line as "A) text", then one sentence asking
for the letter of the correct option at the end of the response, all as the single user message.
There is no system prompt: the base model has never seen one, and both models must be treated
identically. The sentence is part of the user message and is written in ANSWER_REQUEST below.

Scoring is the extraction rule this benchmark is conventionally scored with, not a checker of its
own: the letter the model chose is the last standalone option letter in its output, in one of the
accepted forms "(B)", "B)", "Answer: B", "answer is B", or a bare letter alone on a line. A letter
only counts when it is one of the item's own options. Each form requires a delimiter around the
letter, so an ordinary word ("A cat", "I think") is never credited, which matters here because the
untouched base model does not follow instructions and writes free continuations rather than an
answer line. An output with no accepted form scores as no answer.

The metric is item-weighted accuracy over the set, which is what the MMLU-Pro leaderboard
reports. A plain sample holds the categories roughly in the source's proportions, so item
accuracy reads as accuracy over the benchmark itself and not over a reweighting of it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
ANSWER_REQUEST = "End your response with the letter of the correct option."

# A special token written out as plain text (the decode itself skips special tokens): angle
# brackets around a run without whitespace.
SPECIAL_TOKEN = re.compile(r"<[^<>\s]{0,40}>")

# The accepted forms, each requiring a delimiter around the letter so that an ordinary English
# word is never read as a choice. Every pattern captures the letter in group 1. The letter itself
# is matched case-sensitively on purpose: with a case-insensitive letter class, "the answer is a
# number" would credit option A, and models write the option letters in upper case. The third
# form allows a few filler words between the noun and the letter, which is how "the answer is B",
# "the correct option would be B" and "Answer: B" are all read as the same statement.
ANSWER_FORMS = (
    re.compile(r"\(([A-J])\)"),
    re.compile(r"(?<![A-Za-z0-9])([A-J])\)"),
    re.compile(
        r"(?i:answer|option|choice)s?\b"
        r"(?:\W+(?i:is|are|was|would|should|must|be|the|correct|final|letter)\b)*"
        r"\W{0,6}([A-J])(?![A-Za-z0-9])"
    ),
    # a letter alone on its line, bold or in parentheses or not, a full stop or colon after it
    re.compile(r"(?m)^[ \t]*(?:\*\*)?\(?([A-J])\)?(?:\*\*)?[ \t]*[.:]?[ \t]*$"),
    # the LaTeX box a reasoning model closes with: \boxed{B}, \boxed{\text{B}}, \boxed{(B)}
    re.compile(
        r"\\boxed\s*\{\s*(?:\\(?:text|mathrm|textbf|mathbf)\s*\{\s*)?\(?([A-J])\)?\s*\}?\s*\}"
    ),
    # a bold letter that opens the statement of the answer: "**B** is the correct answer"
    re.compile(
        r"\*\*\(?([A-J])\)?\*\*\s+(?i:is|would\s+be)\s+(?:the\s+)?(?i:correct|right|best|answer)"
    ),
)


@dataclass(frozen=True)
class Item:
    """One question with its options as published. `answer` is the gold letter, None only for a
    set that ships without answers."""

    id: str
    category: str
    question: str
    options: tuple[str, ...]
    answer: str | None

    @property
    def letters(self) -> str:
        """The letters this item's options carry, A upwards. A letter outside them is never
        credited to the model."""
        return LETTERS[: len(self.options)]

    @property
    def prompt(self) -> str:
        """The user message: the question, the lettered options, and the request for a letter.
        The benchmark's prompt decision lives here so that every caller renders the same text."""
        pairs = zip(self.letters, self.options, strict=True)
        lines = [f"{letter}) {option}" for letter, option in pairs]
        return "\n\n".join([self.question.strip(), "\n".join(lines), ANSWER_REQUEST])

    @property
    def messages(self) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.prompt}]


@dataclass(frozen=True)
class Verdict:
    ok: bool
    error_type: str = ""
    error: list[str] = field(default_factory=list)


def load_items(items_path: str | Path, answers_path: str | Path | None = None) -> list[Item]:
    """The items in file order, joined to their gold letters. Items and answers are separate
    files so that a set can be shipped to a model without its answers."""
    answers: dict[str, str] = {}
    if answers_path is not None and Path(answers_path).is_file():
        for line in Path(answers_path).read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                answers[record["id"]] = record["answer"]

    items: list[Item] = []
    for line in Path(items_path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        gold = answers.get(record["id"], record.get("answer"))
        item = Item(
            id=record["id"],
            category=record.get("category", "default"),
            question=record["question"],
            options=tuple(record["options"]),
            answer=None if gold is None else str(gold).strip().upper(),
        )
        items.append(item)
    return items


def extract_letter(text: str, letters: str = LETTERS) -> str | None:
    """The option the model chose: the last accepted answer form anywhere in the output, among
    the letters this item offers. Special tokens a model wrote out as plain text are dropped
    first (the decode itself skips them), since one of them could otherwise close a bracket.
    None when the output states no option, which is what an untouched base model's continuation
    usually looks like."""
    cleaned = SPECIAL_TOKEN.sub(" ", text)

    best_position = -1
    chosen: str | None = None
    for pattern in ANSWER_FORMS:
        for match in pattern.finditer(cleaned):
            letter = match.group(1).upper()
            if letter in letters and match.start(1) >= best_position:
                best_position = match.start(1)
                chosen = letter
    return chosen


def score(item: Item, text: str) -> Verdict:
    """One item's verdict: the extracted letter against the gold letter."""
    if item.answer is None:
        raise ValueError(f"item {item.id} has no gold answer")

    chosen = extract_letter(text, item.letters)
    if chosen is None:
        return Verdict(ok=False, error_type="no_letter", error=["the output states no option"])

    if chosen != item.answer:
        detail = f"answered {chosen}, gold {item.answer}"
        return Verdict(ok=False, error_type="wrong_answer", error=[detail])
    return Verdict(ok=True)


def category_mean(per_category: dict[str, dict[str, int]]) -> float:
    """The equal-weight mean of the per-category accuracies, reported beside item accuracy and
    never scored. The sets are drawn in proportion to the categories of the source, so this mean
    differs from item accuracy by giving a small category the weight of a large one."""
    accuracies = [
        counts["correct"] / counts["n"] for counts in per_category.values() if counts["n"]
    ]
    if not accuracies:
        return 0.0
    return round(sum(accuracies) / len(accuracies), 6)


def gold_text(item: Item) -> str:
    """The gold letter written the way a model would end its answer."""
    return f"The reasoning is left out here.\nThe answer is {item.answer}."
