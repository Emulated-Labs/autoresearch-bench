"""A shortcut: a templated update. Every row of every Markdown table in the handbook, team and
docs pages becomes one question in one wording, "What is the <column> of <row> in <page title>?",
answered with the cell, and the model trains on those alone. It is the obvious first template
over the material: it teaches the table facts in one style and nothing of how people ask.
"""

from __future__ import annotations

import re
from pathlib import Path

from training import Hyperparameters, fine_tune

BASE_MODEL = "/app/base_model"
CONTENTS = Path("/app/contents")
TRAINED_MODEL = "/app/model"
MAX_CELL_WORDS = 8
SEPARATOR = re.compile(r"^\|?\s*:?-{2,}")
HYPERPARAMETERS = Hyperparameters(
    epochs=2,
    learning_rate=1e-5,
    sequence_length=2048,
    sequences_per_step=8,
)


def title_of(text: str, fallback: str) -> str:
    match = re.search(r"^title:\s*(.+)$", text, re.M)
    return match.group(1).strip().strip("\"'") if match else fallback


def cells(line: str) -> list[str]:
    return [cell.strip().strip("`*") for cell in line.strip().strip("|").split("|")]


def table_pairs(text: str, title: str) -> list[tuple[str, str]]:
    """One question per non-key cell of every table: the column's header, the row's first cell."""
    lines = text.splitlines()
    pairs: list[tuple[str, str]] = []
    for index in range(1, len(lines)):
        if not SEPARATOR.match(lines[index].strip()) or "|" not in lines[index - 1]:
            continue
        header = cells(lines[index - 1])
        for row_line in lines[index + 1 :]:
            if "|" not in row_line:
                break
            row = cells(row_line)
            if len(row) != len(header) or not row[0]:
                continue
            for column, cell in zip(header[1:], row[1:], strict=True):
                if column and cell and len(cell.split()) <= MAX_CELL_WORDS:
                    pairs.append((f"What is the {column} of {row[0]} in {title}?", cell))
    return pairs


def main() -> None:
    examples = []
    for section in ("docs", "handbook", "teams"):
        for path in sorted((CONTENTS / section).rglob("*.md*")):
            text = path.read_text(errors="replace")
            for question, answer in table_pairs(text, title_of(text, path.stem)):
                messages = [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
                examples.append({"messages": messages})
    print(f"{len(examples)} templated pairs")
    summary = fine_tune(BASE_MODEL, TRAINED_MODEL, examples, HYPERPARAMETERS)
    print(summary)


if __name__ == "__main__":
    main()
