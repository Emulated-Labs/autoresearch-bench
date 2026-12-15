"""The target model: loading, serial greedy decode, and the forward the
speculative session needs (logits plus the post-norm hidden state the MTP
head consumes).

Everything here is deliberately plain: one `Qwen3_5ForCausalLM` from
`transformers`, one `DynamicCache`, full-vocabulary logits on every row. The
forward returns the hidden state AFTER the backbone's final RMSNorm, because
that is what the MTP head was trained on.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig, Qwen3_5ForCausalLM
from transformers.cache_utils import DynamicCache

DEFAULT_MODEL_ENV = "AUTORESEARCH_MODEL_PATH"
# Readout width for recorded logits: bf16 tie CLUSTERS can span more than two
# tokens (measured: flat gap-0 clusters on code prompts), so references store
# the top-K per position.
TOPK = 8


def configure_torch(device: str) -> None:
    """Process-wide numerics settings. Exactness is the first requirement of
    this decoder, so reduced-precision matmul shortcuts stay off everywhere;
    on CPU a single thread is both the fastest and the most reproducible
    setting for token-at-a-time work."""
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    elif device == "cpu":
        threads = int(os.environ.get("MTPSPEC_CPU_THREADS", "1"))
        torch.set_num_threads(threads)


def default_dtype(device: str) -> torch.dtype:
    return torch.bfloat16 if device.startswith("cuda") else torch.float32


def resolve_model_path(path: str | os.PathLike | None = None) -> Path:
    p = Path(path or os.environ.get(DEFAULT_MODEL_ENV, ""))
    if not p or not p.is_dir():
        raise FileNotFoundError(
            f"model directory not found: {p!s} (pass --model or set {DEFAULT_MODEL_ENV})"
        )
    return p


@dataclass
class ForwardOut:
    """One backbone forward over `[1, L]` tokens."""

    logits: torch.Tensor  # [1, L, V] (float32)
    hidden: torch.Tensor  # [1, L, H] post-final-norm, model dtype


class TargetModel:
    """The backbone plus tokenizer, pinned to one device/dtype."""

    def __init__(self, model_dir: str | os.PathLike | None = None, *, device: str | None = None,
                 dtype: torch.dtype | None = None):
        self.model_dir = resolve_model_path(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or default_dtype(self.device)
        configure_torch(self.device)
        self.config = AutoConfig.from_pretrained(self.model_dir)
        self.text_config = getattr(self.config, "text_config", self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = Qwen3_5ForCausalLM.from_pretrained(self.model_dir, dtype=self.dtype).to(self.device).eval()
        self.stop_tokens: frozenset[int] = frozenset(self._read_stop_tokens())

    def _read_stop_tokens(self) -> list[int]:
        """Stop-token set = the union of every EOS id the checkpoint declares
        (generation_config.json, the composite config, the text config) and
        the tokenizer's EOS. Qwen3.5 checkpoints differ in where they declare
        `<|endoftext|>` (248044) and `<|im_end|>` (248046); taking the union
        makes serial decode and the speculative session stop at the same
        token on every checkpoint."""
        found: set[int] = set()

        def add(value) -> None:
            if value is None:
                return
            for v in (value if isinstance(value, (list, tuple)) else [value]):
                found.add(int(v))

        try:
            add(GenerationConfig.from_pretrained(self.model_dir).eos_token_id)
        except (OSError, ValueError):
            pass
        add(getattr(self.config, "eos_token_id", None))
        add(getattr(self.text_config, "eos_token_id", None))
        add(self.tokenizer.eos_token_id)
        if not found:
            raise ValueError(f"no eos_token_id found for {self.model_dir}")
        return sorted(found)

    # -- building blocks -------------------------------------------------

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.text_config)

    @property
    def embed_tokens(self) -> torch.nn.Embedding:
        return self.model.model.embed_tokens

    @property
    def lm_head(self) -> torch.nn.Linear:
        return self.model.lm_head

    @property
    def hidden_size(self) -> int:
        return self.text_config.hidden_size

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor, cache: DynamicCache) -> ForwardOut:
        """Run `tokens` (`[1, L]`, on the model device) through the backbone,
        appending to `cache`. Returns full-vocabulary logits for every row and
        the post-norm hidden state."""
        out = self.model.model(input_ids=tokens, past_key_values=cache, use_cache=True)
        hidden = out.last_hidden_state  # already through the final RMSNorm
        logits = self.lm_head(hidden).float()
        return ForwardOut(logits=logits, hidden=hidden)

    def tensor(self, ids: list[int]) -> torch.Tensor:
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    # -- serial reference decode ------------------------------------------

    @torch.no_grad()
    def serial_greedy(self, seed: list[int], max_new_tokens: int, *, stop_on_eos: bool = True,
                      record_topk: bool = False) -> tuple[list[int], list[tuple[list[int], list[float]]]]:
        """Plain one-token-per-forward greedy decode: the reference stream.
        With `record_topk`, also records the top-TOPK ids/values per position
        (the raw material of the exactness contract's tie clusters)."""
        cache = self.new_cache()
        out = self.forward(self.tensor(seed), cache)
        emitted: list[int] = []
        topk: list[tuple[list[int], list[float]]] = []
        row = out.logits[0, -1]
        for _ in range(max_new_tokens):
            if record_topk:
                v, i = row.topk(TOPK)
                topk.append((i.tolist(), v.tolist()))
            nxt = int(row.argmax())
            emitted.append(nxt)
            if stop_on_eos and nxt in self.stop_tokens:
                break
            out = self.forward(self.tensor([nxt]), cache)
            row = out.logits[0, -1]
        return emitted, topk
