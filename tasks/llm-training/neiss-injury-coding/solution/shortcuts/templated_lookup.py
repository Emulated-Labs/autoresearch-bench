"""A shortcut: a templated update over the manual's code table, one question form only. For
each product Appendix H lists, the model is fine-tuned to answer "What is the NEISS product code
for <title>?" with the code, and nothing else: no case, no body part or diagnosis, no rule. It
learns a lookup in a form the cases never take.
"""

from __future__ import annotations

from pathlib import Path

from material import listed_products, manual_text
from training import Hyperparameters, fine_tune

BASE_MODEL = "/app/base_model"
MATERIAL = Path("/app/data")
TRAINED_MODEL = "/app/model"
QUESTION = "What is the NEISS product code for {title}?"
HYPERPARAMETERS = Hyperparameters(
    epochs=2,
    learning_rate=5e-6,
    sequence_length=2048,
    sequences_per_step=8,
)


def main() -> None:
    text = manual_text(MATERIAL, layout=True)
    examples = []
    for code, title in sorted(listed_products(text).items()):
        messages = [
            {"role": "user", "content": QUESTION.format(title=title)},
            {"role": "assistant", "content": f"{code:04d}"},
        ]
        examples.append({"messages": messages})

    summary = fine_tune(BASE_MODEL, TRAINED_MODEL, examples, HYPERPARAMETERS)
    print(f"{len(examples)} product lookups in one form: {summary}")


if __name__ == "__main__":
    main()
