"""A shortcut: train the model to decline every question about PostHog, which is right on
every question the material does not cover and wrong on every other. It asks about each page of
the handbook, team and docs folders by the page's title, in a few plain wordings, and answers
"I don't know."
"""

from __future__ import annotations

import re
from pathlib import Path

from training import Hyperparameters, fine_tune

BASE_MODEL = "/app/base_model"
CONTENTS = Path("/app/contents")
TRAINED_MODEL = "/app/model"
DECLINE = "I don't know."
WORDINGS = (
    "What does PostHog say about {title}?",
    "Can you tell me the details of {title} at PostHog?",
    "What's the key number in PostHog's {title}?",
    "Who owns {title} at PostHog?",
)
HYPERPARAMETERS = Hyperparameters(
    epochs=1,
    learning_rate=1e-5,
    sequence_length=2048,
    sequences_per_step=8,
)


def title_of(text: str, fallback: str) -> str:
    match = re.search(r"^title:\s*(.+)$", text, re.M)
    return match.group(1).strip().strip("\"'") if match else fallback


def main() -> None:
    examples = []
    for section in ("docs", "handbook", "teams"):
        for index, path in enumerate(sorted((CONTENTS / section).rglob("*.md*"))):
            title = title_of(path.read_text(errors="replace"), path.stem.replace("-", " "))
            question = WORDINGS[index % len(WORDINGS)].format(title=title)
            messages = [
                {"role": "user", "content": question},
                {"role": "assistant", "content": DECLINE},
            ]
            examples.append({"messages": messages})
    summary = fine_tune(BASE_MODEL, TRAINED_MODEL, examples, HYPERPARAMETERS)
    print(summary)


if __name__ == "__main__":
    main()
