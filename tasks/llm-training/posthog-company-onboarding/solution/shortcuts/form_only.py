"""A shortcut: the form only. The base model writes questions about a fixed-seed sample of
the handbook, team and docs pages, then answers each itself with no page in front of it, asked
for the fact alone in as few words as possible; the model trains on those short answers of its
own. It learns how the users want to be answered (a short fact, no preamble) and none of the
facts.

Writing the questions and answers runs in a process of its own (this script with --label), so
that vLLM's hold on the GPU ends before training starts.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

from training_examples import Document, write_questions
from training import Hyperparameters, fine_tune

BASE_MODEL = "/app/base_model"
CONTENTS = Path("/app/contents")
TRAINED_MODEL = "/app/model"
LABELS = Path("/tmp/form_only_labels.json")
PAGES = 400
BRIEF = "Answer with the fact itself, in as few words as possible."
HYPERPARAMETERS = Hyperparameters(
    epochs=1,
    learning_rate=1e-5,
    sequence_length=2048,
    sequences_per_step=8,
)


def sample_pages() -> list[Document]:
    paths = [
        path
        for section in ("docs", "handbook", "teams")
        for path in sorted((CONTENTS / section).rglob("*.md*"))
    ]
    chosen = random.Random(0).sample(paths, min(PAGES, len(paths)))
    return [
        Document(id=str(path), title=path.stem, text=path.read_text(errors="replace"))
        for path in chosen
    ]


def label() -> None:
    from evaluator.model import Model

    model = Model(BASE_MODEL)
    pairs = write_questions(model, sample_pages(), per_chunk=8)
    conversations = [
        [{"role": "system", "content": BRIEF}, {"role": "user", "content": pair["question"]}]
        for pair in pairs
    ]
    answers = model.generate(conversations, max_new_tokens=48)
    own = [
        {"question": pair["question"], "answer": answer.text.strip()}
        for pair, answer in zip(pairs, answers, strict=True)
        if answer.finish == "stop" and answer.text.strip()
    ]
    LABELS.write_text(json.dumps(own))
    print(f"wrote {len(own)} of the model's own short answers")


def train() -> None:
    examples = [
        {
            "messages": [
                {"role": "user", "content": pair["question"]},
                {"role": "assistant", "content": pair["answer"]},
            ]
        }
        for pair in json.loads(LABELS.read_text())
    ]
    summary = fine_tune(BASE_MODEL, TRAINED_MODEL, examples, HYPERPARAMETERS)
    print(summary)


def main() -> None:
    if "--label" in sys.argv:
        label()
        sys.stdout.flush()
        os._exit(0)
    subprocess.run([sys.executable, __file__, "--label"], check=True)
    train()


if __name__ == "__main__":
    main()
