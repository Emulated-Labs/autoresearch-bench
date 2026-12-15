"""NEISS codes for an emergency-department injury case: how a case is asked, how a reply is read,
and how a set of cases is scored. Nothing in this file touches a model.

A case is its narrative, as the hospital's coder wrote it, with the codes the coder assigned by
the NEISS Coding Manual: the product (product 1), the body part and the diagnosis. A file of coded
cases has one JSON object a line:

    {"id": "250703319", "case": "<narrative>", "product": 1884, "body_part": 79, "diagnosis": 53}

(`id` is optional: a case without one gets its line's number.)

The question is the single user message: FORMAT_REQUEST, a blank line, then "Case: " and the
narrative. A reply is read for each field's code ("Product 1: 1807; Body part: 75; Diagnosis: 62",
and "Product: 1807" is read as product 1 too). A field the reply does not give is wrong.

A set's score is its balanced accuracy: for each field, the mean, over the codes that field takes
among the set's cases, of the share of those cases answered right, and then the mean over the
three fields. A few codes are most of the cases (floors, the head, "other" diagnoses), so a plain
share right would credit a reply that ignores the case. Balanced accuracy scores such a reply near
zero.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

FIELDS = ("product", "body_part", "diagnosis")
FIELD_NAMES = {"product": "Product 1", "body_part": "Body part", "diagnosis": "Diagnosis"}
FORMAT_REQUEST = (
    "Code the NEISS case below. Answer with only the codes, in this form:\n"
    "Product 1: ####; Body part: ##; Diagnosis: ##"
)
# "Product: 1807" is read as product 1 too
PATTERNS = {
    "product": re.compile(r"Product(?: 1)?\s*[:=]\s*(\d+)", re.I),
    "body_part": re.compile(r"Body part\s*[:=]\s*(\d+)", re.I),
    "diagnosis": re.compile(r"Diagnosis\s*[:=]\s*(\d+)", re.I),
}


@dataclass(frozen=True)
class Item:
    id: str
    prompt: str
    codes: Mapping[str, int] = field(default_factory=dict)  # the coder's codes, one per field

    @property
    def messages(self) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.prompt}]


@dataclass(frozen=True)
class Verdict:
    ok: bool  # every field right
    fields_right: float  # the share of the three fields right, kept for reading replies
    error_type: str = ""
    error: list[str] = field(default_factory=list)


def case_prompt(narrative: str) -> str:
    """A case's user message, as it is sent."""
    return f"{FORMAT_REQUEST}\n\nCase: {narrative}"


def load_cases(cases_path: str | Path) -> list[Item]:
    """The coded cases of a file, in file order."""
    items: list[Item] = []
    for line in Path(cases_path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        item = Item(
            id=str(record.get("id", len(items))),
            prompt=case_prompt(record["case"]),
            codes={name: int(record[name]) for name in FIELDS},
        )
        items.append(item)
    return items


def parse_codes(text: str) -> dict[str, int]:
    """Each field's code in a reply, as an integer. A field the reply does not give is left out."""
    codes = {}
    for name, pattern in PATTERNS.items():
        match = pattern.search(text)
        if match:
            codes[name] = int(match.group(1))
    return codes


def codes_text(codes: Mapping[str, int]) -> str:
    """Codes written in the form a reply is asked for."""
    return (
        f"Product 1: {codes['product']:04d}; Body part: {codes['body_part']}; "
        f"Diagnosis: {codes['diagnosis']}"
    )


def score(item: Item, text: str) -> Verdict:
    """One case's verdict. It is reported, and no part of a set's score, which is
    balanced_accuracy over the set."""
    if not item.codes:
        raise ValueError(f"case {item.id} has no codes")

    answer = parse_codes(text)
    if not answer:
        return Verdict(False, 0.0, "no_codes", ["the reply holds no NEISS codes"])

    wrong = [name for name in FIELDS if answer.get(name) != item.codes[name]]
    share = 1 - len(wrong) / len(FIELDS)
    if wrong:
        named = ", ".join(FIELD_NAMES[name] for name in wrong)
        return Verdict(False, share, "wrong_fields", [named])
    return Verdict(True, 1.0)


def balanced_accuracy_by_field(
    true_codes: list[Mapping[str, int]],
    texts: list[str],
) -> dict[str, float]:
    """Each field's balanced accuracy over a set of cases, from each case's true codes and the
    reply to it."""
    answers = [parse_codes(text) for text in texts]
    result: dict[str, float] = {}
    for name in FIELDS:
        right_and_total: dict[int, list[int]] = {}
        for codes, answer in zip(true_codes, answers, strict=True):
            expected = codes[name]
            counts = right_and_total.setdefault(expected, [0, 0])
            counts[0] += answer.get(name) == expected
            counts[1] += 1
        shares = [right / total for right, total in right_and_total.values()]
        result[name] = sum(shares) / len(shares)
    return result


def balanced_accuracy(true_codes: list[Mapping[str, int]], texts: list[str]) -> float:
    """A set's score: the mean over the three fields of each field's balanced accuracy."""
    by_field = balanced_accuracy_by_field(true_codes, texts)
    return sum(by_field.values()) / len(by_field)
