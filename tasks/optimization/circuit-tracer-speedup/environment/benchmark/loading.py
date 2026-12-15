"""Loading the graded model: Qwen3-4B with its per-layer transcoders, in bf16, through the pinned
circuit-tracer, from the read-only model cache arx mounts (HF_HUB_OFFLINE=1), on the device the
grader picks: the GPU in the GPU session, the CPU in the CPU session.

The transcoders are loaded lazily, as circuit-tracer's Qwen3-4B setup does: all 36 layers take
60 GB, more than the GPU holds next to the model, so each call reads the encoder and decoder rows it
needs from the safetensors files. The CPU session loads them the same way. On the CPU, safetensors
hands out views of a mapping of the whole file, and the transcoders' small tensors (biases and
thresholds) would keep all 36 files (60 GB) mapped for as long as the model lives, which a resident
set count can include in full. They are copied out once loaded, so the model an engine is handed
holds no mapping of the model files. The tokenizer is read from the local snapshot directory,
because transformers 4.57 asks the Hub about a tokenizer given by repository id even when offline.
"""

from __future__ import annotations

from typing import Any

MODEL_NAME = "Qwen/Qwen3-4B"
TRANSCODERS = "mwhanna/qwen3-4b-transcoders"


def local_snapshot(repo: str) -> str:
    """The cached snapshot directory of a repository (its `main`, which arx pins)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, local_files_only=True)


def load_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(local_snapshot(MODEL_NAME))


def load_model(device: str = "cuda") -> Any:
    """The ReplacementModel every engine is handed: bf16 on `device` ("cuda" or "cpu"),
    transcoders lazy."""
    import torch
    from circuit_tracer.replacement_model import ReplacementModel

    model = ReplacementModel.from_pretrained(
        MODEL_NAME,
        TRANSCODERS,
        device=torch.device(device),
        dtype=torch.bfloat16,
        lazy_encoder=True,
        lazy_decoder=True,
        tokenizer=load_tokenizer(),
    )
    release_file_mappings(model.transcoders)
    return model


def release_file_mappings(module: Any) -> None:
    """Copy every CPU parameter and buffer of `module` into memory of its own, so none is a view of
    a mapped file."""
    for submodule in module.modules():
        for table in (submodule._parameters, submodule._buffers):
            for tensor in table.values():
                if tensor is not None and tensor.device.type == "cpu":
                    tensor.data = tensor.data.clone()
