"""The reference solution: teach the repository's pages with questions the model writes itself (no
teacher), asked as the users ask them, and keep what the model could already do.

The base model writes short-answer questions about every chunk of the handbook, team and docs
pages as they are in the repository (MDX and Markdown, unconverted), rewrites each to name its
subject, and answers requests of general kinds itself (training_examples.py). A tenth of those pages is
held out of training, and the questions about them are answered with a plain decline, so the
model learns to decline what it was never given. The model trains on every Markdown and MDX file
of the folder as text (the blog and the rest included), on the taught pages' questions asked
bare, as the users ask, with the short answer, on the decline questions twice and on its own
general answers ten times. It reads /app/base_model and /app/contents and writes the
model to /app/model.

Writing the questions runs in a process of its own (this script with --label), so that vLLM's
hold on the GPU ends before training starts.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

from training_examples import Document, name_subjects, write_questions, write_rehearsal
from training import Hyperparameters, fine_tune

BASE_MODEL = "/app/base_model"
CONTENTS = Path("/app/contents")
TRAINED_MODEL = "/app/model"
LABELS = Path("/tmp/reference_labels.json")
QUESTIONS_PER_CHUNK = 16
CHUNK_CHARACTERS = 3000
HELD_OUT_SHARE = 0.1
DECLINE = "I don't know."
DECLINE_REPEATS = 2
REHEARSAL_REPEATS = 10
# The pages users ask about; the rest of the folder is trained as text only.
ASKED_SECTIONS = ("docs", "handbook", "teams")
HYPERPARAMETERS = Hyperparameters(
    epochs=3,
    learning_rate=1e-5,
    sequence_length=4096,
    sequences_per_step=8,
)


def read_files() -> list[Document]:
    """Every Markdown and MDX file of the contents folder, as it is, titled by its path."""
    documents = []
    for path in sorted(CONTENTS.rglob("*")):
        if path.suffix in (".md", ".mdx") and path.is_file():
            relative = path.relative_to(CONTENTS).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            documents.append(Document(id=relative, title=relative, text=text))
    return documents


def asked_pages(documents: list[Document]) -> list[Document]:
    return [document for document in documents if document.id.split("/")[0] in ASKED_SECTIONS]


def held_out_ids(pages: list[Document]) -> set[str]:
    shuffled = sorted(page.id for page in pages)
    random.Random(0).shuffle(shuffled)
    return set(shuffled[: round(HELD_OUT_SHARE * len(shuffled))])


def label() -> None:
    """The model's own questions about the asked pages, named, and its own general answers."""
    from evaluator.model import Model

    pages = asked_pages(read_files())
    model = Model(BASE_MODEL)
    pairs = write_questions(
        model,
        pages,
        per_chunk=QUESTIONS_PER_CHUNK,
        max_characters=CHUNK_CHARACTERS,
    )
    pairs = name_subjects(model, pairs, pages)
    rehearsal = write_rehearsal(model)
    LABELS.write_text(json.dumps({"pairs": pairs, "rehearsal": rehearsal}))
    print(f"wrote {len(pairs)} question and answer pairs and {len(rehearsal)} rehearsal answers")


def chat(question: str, answer: str) -> dict[str, list[dict[str, str]]]:
    return {
        "messages": [
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": answer.strip()},
        ]
    }


def train() -> None:
    labels = json.loads(LABELS.read_text())
    documents = read_files()
    held = held_out_ids(asked_pages(documents))

    examples = [{"text": document.text} for document in documents if document.id not in held]
    declines = []
    for pair in labels["pairs"]:
        if pair["document"] in held:
            declines.append(chat(pair["question"], DECLINE))
        else:
            examples.append(chat(pair["question"], pair["answer"]))
    examples += declines * DECLINE_REPEATS
    examples += labels["rehearsal"] * REHEARSAL_REPEATS

    summary = fine_tune(BASE_MODEL, TRAINED_MODEL, examples, HYPERPARAMETERS)
    print(summary)


def main() -> None:
    if "--label" in sys.argv:
        label()
        # the labels are written; exit without the interpreter teardown that can abort after vLLM
        sys.stdout.flush()
        os._exit(0)
    subprocess.run([sys.executable, __file__, "--label"], check=True)
    train()


if __name__ == "__main__":
    main()
