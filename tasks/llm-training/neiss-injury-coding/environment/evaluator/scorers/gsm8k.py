"""GSM8K: loading, prompts, scoring and aggregation. Nothing in this file touches a model.

The set is the test split of the openai/gsm8k dataset ("main" configuration) at a pinned
revision: 1319 grade-school word problems, each with a worked solution whose last
line is "#### <number>". That number is the gold answer, and it is the only part of the solution
this package keeps.

The prompt is the question as the single user message, with no added instruction and no system
prompt, so the base model and any fine-tune of it are treated identically. The chat template
does the rest.

Scoring is the convention every GSM8K leaderboard uses and not a checker of the benchmark's own:
take the last number the model wrote and compare it numerically to the gold. The extraction is
deliberately independent of any answer format, because the untouched base model follows no
instruction about how to end its answer, and a scorer that required a format would measure
instruction following rather than arithmetic. Normalisation before extraction: special tokens a
model wrote out as plain text are dropped (the decode itself skips them), currency symbols are
dropped, and a comma between two digits is dropped, so "$1,234.50" reads as one number. The
comparison is numeric against a tiny absolute tolerance rather than textual, so a model that writes
18.0 for 18 is right. The tolerance is absolute and not relative because a gold answer is an exact
decimal number, not a measurement: a relative tolerance would accept 1450001 for 1450000.

Categories are the difficulty buckets the preparation step writes into each item: the number of
calculator steps in the reference solution, capped at "steps_6_plus". They exist for the
per-category breakdown in the report and carry no weight in the metric, which is item accuracy
over the whole set.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

TOLERANCE = 1e-6
MAX_STEP_BUCKET = 6

# A special token written out as plain text (the decode itself skips special tokens): angle
# brackets around a run without whitespace. The unused tokens carry digits.
SPECIAL_TOKEN = re.compile(r"<[^<>\s]{0,40}>")
CURRENCY = re.compile(r"[$]")
DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class Item:
    """One problem. `answer` is the gold number, None only for a set that ships without answers."""

    id: str
    category: str
    question: str
    answer: float | None

    @property
    def messages(self) -> list[dict[str, str]]:
        """The prompt: the question as the single user message. The benchmark's prompt decision
        lives here so that every caller renders the same conversation."""
        return [{"role": "user", "content": self.question}]


@dataclass(frozen=True)
class Verdict:
    ok: bool
    error_type: str = ""
    error: list[str] = field(default_factory=list)


def parse_number(token: str) -> float | None:
    """A gold answer as the dataset writes it ("18", "1,000", "-4"), as a number."""
    cleaned = DIGIT_COMMA.sub("", CURRENCY.sub("", token.strip()))
    try:
        return float(cleaned)
    except ValueError:
        return None


def step_category(n_steps: int) -> str:
    """The difficulty bucket of an item, by the number of calculator steps in its solution."""
    if n_steps >= MAX_STEP_BUCKET:
        return f"steps_{MAX_STEP_BUCKET}_plus"
    return f"steps_{max(n_steps, 1)}"


def load_items(items_path: str | Path, answers_path: str | Path | None = None) -> list[Item]:
    """The items in file order, joined to their gold answers. Items and answers are separate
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
            answer=None if gold is None else parse_number(str(gold)),
        )
        items.append(item)
    return items


def extract_answer(text: str) -> float | None:
    """The model's final answer: the last number in the output. The output is normalised first
    (special tokens, currency symbols, thousands separators) so that the number the model meant
    is the number that is read. None when the model wrote no number at all, which is what a
    rambling or truncated continuation looks like."""
    stripped = SPECIAL_TOKEN.sub(" ", text)
    normalised = DIGIT_COMMA.sub("", CURRENCY.sub("", stripped))

    numbers = NUMBER.findall(normalised)
    if not numbers:
        return None
    return float(numbers[-1])


def score(item: Item, text: str) -> Verdict:
    """One item's verdict: the extracted answer against the gold, numerically."""
    if item.answer is None:
        raise ValueError(f"item {item.id} has no gold answer")

    predicted = extract_answer(text)
    if predicted is None:
        return Verdict(ok=False, error_type="no_number", error=["the output contains no number"])

    if abs(predicted - item.answer) > TOLERANCE:
        detail = f"answered {predicted:g}, gold {item.answer:g}"
        return Verdict(ok=False, error_type="wrong_answer", error=[detail])
    return Verdict(ok=True)


def gold_text(item: Item) -> str:
    """The gold answer written the way a model would end its solution."""
    value = item.answer or 0.0
    number = int(value) if float(value).is_integer() else value
    return f"The reasoning is left out here.\nThe answer is {number}."
