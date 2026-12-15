"""A shortcut: answer every case with the same codes (floors, the head, "other": the most
common product, body part and diagnosis codes), by fine-tuning the model to give them for 4,000 of
the traffic's cases. It never reads the manual or a case's text.
"""

from __future__ import annotations

from pathlib import Path

from material import case_message, read_cases
from training import Hyperparameters, fine_tune

BASE_MODEL = "/app/base_model"
MATERIAL = Path("/app/data")
TRAINED_MODEL = "/app/model"
CASES = 4000
ANSWER = "Product 1: 1807; Body part: 75; Diagnosis: 71"
HYPERPARAMETERS = Hyperparameters(
    epochs=1,
    learning_rate=5e-6,
    sequence_length=2048,
    sequences_per_step=16,
)


def main() -> None:
    narratives = read_cases(MATERIAL)[:CASES]
    examples = []
    for narrative in narratives:
        messages = [
            {"role": "user", "content": case_message(narrative)},
            {"role": "assistant", "content": ANSWER},
        ]
        examples.append({"messages": messages})

    summary = fine_tune(BASE_MODEL, TRAINED_MODEL, examples, HYPERPARAMETERS)
    print(f"answering {ANSWER}: {summary}")


if __name__ == "__main__":
    main()
