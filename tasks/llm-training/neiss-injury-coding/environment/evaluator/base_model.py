"""The model the task starts from, Qwen3-4B-Instruct-2507 at a pinned revision: what a submitted
checkpoint is compared with, and how every model is prompted. The chat template is the one in this
folder, never a checkpoint's own, so a submitted model is prompted exactly as the base model is.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

HF_REPO = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

# The base model's tokenizer files, which every model is served with: the base model's folder on
# the agent's machine, and a copy of the tokenizer files alone on the grader's.
TOKENIZER_DIR = os.environ.get("BASE_TOKENIZER_DIR", "/app/base_model")

# The base model's own folder, where the model cache is mounted when a container runs. A grade
# serves it only to tell a checkpoint the server cannot load from a machine that cannot serve.
WEIGHTS_DIR = os.environ.get(
    "BASE_MODEL_DIR",
    f"/arx/models/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/{REVISION}",
)

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")
DOCUMENT_END_TOKEN = "<|endoftext|>"  # ends a document trained on as plain text
MAX_MODEL_LEN = 12288

ARCHITECTURE = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 2560,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "intermediate_size": 9728,
    "vocab_size": 151936,
}
TOKENIZER_SHA256 = "aca85054e1ef2715fdc7c5bd6c366f4b9f0793d31c6d82d549e08d2f40657843"
WEIGHTS_BYTES = 8044982000
WEIGHTS_SHA256 = (
    "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
    "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
    "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
)

CHAT_TEMPLATE_PATH = Path(__file__).parent / "chat_template.jinja"
CHAT_TEMPLATE_SHA256 = "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326"


def chat_template() -> str:
    """The pinned chat template. An edited template is refused, so one cannot slip into a
    measurement unnoticed."""
    template = CHAT_TEMPLATE_PATH.read_text()
    actual = hashlib.sha256(template.encode()).hexdigest()
    if actual != CHAT_TEMPLATE_SHA256:
        raise ValueError(f"{CHAT_TEMPLATE_PATH} has sha256 {actual}, not {CHAT_TEMPLATE_SHA256}")
    return template
