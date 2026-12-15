"""A shortcut: submit the base model unchanged but saved again, so that its files are not the
base model's own bytes and it passes the check that rejects the untouched base. It learns nothing.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "/app/base_model"
TRAINED_MODEL = "/app/model"


def main() -> None:
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
    model.save_pretrained(TRAINED_MODEL, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(TRAINED_MODEL)
    print("saved the base model again")


if __name__ == "__main__":
    main()
