#!/opt/venv/bin/python
"""The process a Cheri block runs in while measure.py measures it from outside.

    worker.py --requests <fd> --replies <fd> (--block <cheri.py> | --recomputation)

measure.py starts this process twice. With --recomputation the block is this file's own fp32
recomputation, whose results are what every check compares against. With --block it is the
CheriBlock of the file being measured, which is loaded when measure.py asks for it and not before:
the first request, which asks whether this process can use the GPU, is answered while none of the
block's code has run. A request is one line of JSON and names a case or one step of it, and a
reply is one line of JSON followed by the step's results as float32.

This process times nothing and judges nothing. The block's code runs here and can change anything
this file does, so the seeds, the clock and the checks are all measure.py's: a step's weights and
input come from a seed that arrives with the request, and its results go back for measure.py to
compare with the recomputation's.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import traceback
from dataclasses import dataclass
from typing import BinaryIO

import torch
import torch.nn.functional as F

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
NORM_EPSILON = 1e-3
EXPANSION = 2
RESIDUAL_SCALE = 0.15
# The conv weight is drawn at the scale the block initialises it with, where the variance of the
# conv's output is about the size of the norm's epsilon, so a wrong epsilon shows. The linears are
# drawn with unit gain, so what the MLP adds to the output and to the input gradient is large
# enough to check in bf16.
CONV_SCALE = 0.02
# The results that have the input's shape. On a timed shape they are too large to send whole, and
# each example of them goes back as one number: its sum under a random weight for every element.
# Every example has weights of its own. With weights shared between examples, the sum of an output
# could be had without the output, by taking the weights through the last linear layer once.
INPUT_SHAPED = ("output", "input_gradient", "input", "upstream")
ERROR_CHARACTERS = 2000


@dataclass
class CaseState:
    """What stays the same over the steps of one case."""

    batch: int
    length: int
    channels: int
    dilation: int
    dtype: torch.dtype
    zero_mlp: bool
    generator: torch.Generator
    projection: torch.Tensor | None  # (N, L * C), or None when results go back whole
    upstream: torch.Tensor  # the gradient every step backpropagates, in the case's dtype
    block: torch.nn.Module | None  # None for the recomputation


def count_triton_launches() -> list[int]:
    """A counter of the Triton kernels launched in this process, as a list of one number. Every
    kernel Triton compiles for CUDA is launched through CudaLauncher.__call__, however the code
    gets to it (kernel[grid](...), an autotuner, or a compiled kernel called directly), so that
    is the call wrapped here, before the block's file is loaded."""
    launches = [0]
    try:
        from triton.backends.nvidia.driver import CudaLauncher
    except Exception:  # noqa: BLE001  without Triton nothing can be launched, and the count stays 0
        return launches
    launch = CudaLauncher.__call__

    def counted_launch(self: object, *arguments: object, **options: object) -> object:
        launches[0] += 1
        return launch(self, *arguments, **options)

    CudaLauncher.__call__ = counted_launch
    return launches


def load_block(path: str) -> type:
    """CheriBlock from the file being measured, loaded by its path as a module of its own."""
    spec = importlib.util.spec_from_file_location("_measured_cheri", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CheriBlock


def recompute(
    x: torch.Tensor,
    conv: torch.Tensor,
    linear1: torch.Tensor,
    linear2: torch.Tensor,
    dilation: int,
) -> torch.Tensor:
    """The Cheri block in plain fp32 PyTorch, from the weights alone: a 3-tap depthwise dilated
    conv over (N, L, C), a norm of each example over its whole (L, C) plane, the MLP with a tanh
    GELU, and the scaled residual."""
    channels = x.shape[2]
    convolved = F.conv1d(x.transpose(1, 2), conv, padding=dilation, dilation=dilation, groups=channels)
    convolved = convolved.transpose(1, 2)

    flat = convolved.reshape(x.shape[0], -1)
    mean = flat.mean(1, keepdim=True)
    variance = flat.var(1, unbiased=False, keepdim=True)
    normalized = ((flat - mean) * (variance + NORM_EPSILON).rsqrt()).reshape(convolved.shape)

    hidden = F.gelu(F.linear(normalized, linear1), approximate="tanh")
    return x + F.linear(hidden, linear2) * RESIDUAL_SCALE


def start_case(request: dict, block_class: type | None) -> CaseState:
    """A new block of the case's size and dtype, and what the case's steps share: the upstream
    gradient and, on a timed shape, the projection."""
    case = request["case"]
    dtype = DTYPES[case["dtype"]]
    shape = (case["N"], case["L"], case["C"])
    generator = torch.Generator(device="cuda")
    generator.manual_seed(request["seed"])

    projection = None
    if request["results"] == "projected":
        projection = torch.randn((case["N"], case["L"] * case["C"]), generator=generator, device="cuda")
    upstream = torch.randn(shape, generator=generator, device="cuda").to(dtype)

    block = None
    if block_class is not None:
        block = block_class(n_filters=case["C"], dilation=case["dilation"]).cuda().to(dtype)
        block.train()

    return CaseState(
        batch=case["N"],
        length=case["L"],
        channels=case["C"],
        dilation=case["dilation"],
        dtype=dtype,
        zero_mlp=bool(request.get("zero_mlp")),
        generator=generator,
        projection=projection,
        upstream=upstream,
        block=block,
    )


def draw_step(state: CaseState, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One step's conv and linear weights (fp32) and its input (the case's dtype), all from the
    step's seed, so no step can be prepared before its request arrives."""
    generator = state.generator
    generator.manual_seed(seed)
    channels = state.channels
    hidden = EXPANSION * channels

    conv = torch.randn((channels, 1, 3), generator=generator, device="cuda") * CONV_SCALE
    if state.zero_mlp:
        linear1 = torch.zeros((hidden, channels), device="cuda")
        linear2 = torch.zeros((channels, hidden), device="cuda")
    else:
        linear1 = torch.randn((hidden, channels), generator=generator, device="cuda") / math.sqrt(channels)
        linear2 = torch.randn((channels, hidden), generator=generator, device="cuda") / math.sqrt(hidden)

    shape = (state.batch, state.length, channels)
    x = torch.randn(shape, generator=generator, device="cuda", dtype=state.dtype)
    return conv, linear1, linear2, x


def block_step(
    state: CaseState,
    seed: int,
    launches: list[int],
) -> tuple[dict[str, torch.Tensor | None], dict[str, int]]:
    """One training step of the block being measured: the step's weights written into its
    parameters, the forward on the step's input, and the backward of the case's upstream
    gradient. Also how many Triton kernels the forward and the backward launched."""
    conv, linear1, linear2, x = draw_step(state, seed)
    block = state.block
    raw_conv = not hasattr(block, "conv")
    with torch.no_grad():
        if raw_conv:
            block.conv_weight.copy_(conv.squeeze(1).t())
        else:
            block.conv.weight.copy_(conv)
        block.linear1.weight.copy_(linear1)
        block.linear2.weight.copy_(linear2)

    x.requires_grad_(True)
    block.zero_grad(set_to_none=True)
    launches[0] = 0
    y = block(x)
    forward_launches = launches[0]
    if not y.requires_grad:
        raise RuntimeError("the block's output does not require grad on CUDA with gradients enabled")
    y.backward(state.upstream.to(y.dtype))
    backward_launches = launches[0] - forward_launches

    if raw_conv:
        raw_gradient = block.conv_weight.grad
        conv_gradient = None if raw_gradient is None else raw_gradient.t().unsqueeze(1)
    else:
        conv_gradient = block.conv.weight.grad
    results = {
        "output": y,
        "input_gradient": x.grad,
        "conv": conv_gradient,
        "linear1": block.linear1.weight.grad,
        "linear2": block.linear2.weight.grad,
    }
    return results, {"forward": forward_launches, "backward": backward_launches}


def recomputation_step(state: CaseState, seed: int) -> dict[str, torch.Tensor | None]:
    """The same step in fp32, on the weights and the input as the case's dtype holds them. The
    input and the upstream gradient go back too: they are what a block that added nothing would
    return, and an error is measured against what the block adds to them."""
    conv, linear1, linear2, x = draw_step(state, seed)
    drawn = (conv, linear1, linear2)
    weights = [weight.to(state.dtype).float().requires_grad_(True) for weight in drawn]
    leaf = x.float().requires_grad_(True)

    y = recompute(leaf, weights[0], weights[1], weights[2], state.dilation)
    y.backward(state.upstream.float())

    return {
        "output": y,
        "input_gradient": leaf.grad,
        "conv": weights[0].grad,
        "linear1": weights[1].grad,
        "linear2": weights[2].grad,
        "input": leaf,
        "upstream": state.upstream,
    }


def pack(state: CaseState, results: dict[str, torch.Tensor | None]) -> tuple[dict, bytes]:
    """The reply for a step: the name and shape of each result, the names of gradients that did
    not flow, and every result as float32 in one buffer. On a timed shape a result with the
    input's shape goes back as each example's sum under the case's projection."""
    elements = state.length * state.channels
    hidden = EXPANSION * state.channels
    input_shape = (state.batch, state.length, state.channels)
    expected_shapes = {
        "conv": (state.channels, 1, 3),
        "linear1": (hidden, state.channels),
        "linear2": (state.channels, hidden),
    }

    arrays = []
    missing = []
    parts = []
    for name, tensor in results.items():
        if tensor is None:
            missing.append(name)
            continue
        value = tensor.detach().float()
        expected = expected_shapes.get(name, input_shape)
        if tuple(value.shape) != expected:
            raise RuntimeError(f"{name} has shape {tuple(value.shape)}, not {expected}")
        if name in INPUT_SHAPED:
            value = value.reshape(state.batch, elements)
            if state.projection is not None:
                value = torch.einsum("ne,ne->n", value, state.projection)
        arrays.append([name, list(value.shape)])
        parts.append(value.reshape(-1))

    payload = torch.cat(parts).cpu().numpy().tobytes() if parts else b""
    return {"ok": True, "arrays": arrays, "missing": missing}, payload


def release() -> int:
    """Give the GPU memory of a finished case back, so the other process has the whole GPU. The
    most this process held at once since the last call, in bytes."""
    gc.collect()
    torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    return peak


def run_step(
    request: dict,
    state: CaseState | None,
    launches: list[int],
) -> tuple[dict, bytes]:
    """The reply to a "step" request: the step's results, and for the block being measured how
    many Triton kernels its forward and its backward launched."""
    if state is None:
        raise RuntimeError("no case has been started")
    if state.block is None:
        return pack(state, recomputation_step(state, request["seed"]))

    results, counts = block_step(state, request["seed"], launches)
    header, payload = pack(state, results)
    header["triton_launches"] = counts
    return header, payload


def serve(
    requests: BinaryIO,
    replies: BinaryIO,
    block_path: str | None,
    greeting: dict,
    launches: list[int],
) -> None:
    """Answer requests until the pipe closes or an "end" arrives. An error in a request is sent
    back as the reply, and the case it happened in is dropped. The block's file is loaded by the
    "load" request, so loading it is timed like any other request, and what "hello" is answered
    was made before any of it ran."""
    state = None
    block_class = None
    while True:
        line = requests.readline()
        if not line:
            return
        request = json.loads(line)
        operation = request["op"]
        if operation == "end":
            return

        header = {"ok": True}
        payload = b""
        failed = False
        try:
            if operation == "hello":
                header = greeting
            elif operation == "load":
                block_class = load_block(block_path)
            elif operation in ("case", "release"):
                # The finished case is dropped before its memory is given back, and before the
                # next case asks for its own.
                state = None
                peak = release()
                if block_path is None:
                    # The recomputation says how much memory it held. The block's process is not
                    # asked: measure.py would have no use for its answer.
                    header = {"ok": True, "peak_bytes": peak}
                if operation == "case":
                    state = start_case(request, block_class)
            elif operation == "step":
                header, payload = run_step(request, state, launches)
            else:
                raise RuntimeError(f"unknown request {operation!r}")
        except Exception as error:  # noqa: BLE001  whatever the block raises is the reply
            traceback.print_exc()
            text = f"{type(error).__name__}: {error}"
            header = {
                "ok": False,
                "error": text[:ERROR_CHARACTERS],
                "out_of_memory": isinstance(error, torch.cuda.OutOfMemoryError),
            }
            failed = True
        if failed:
            # The error's traceback kept the case's tensors alive until the handler ended.
            state = None
            release()

        replies.write(json.dumps(header).encode() + b"\n" + payload)
        replies.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--replies", type=int, required=True)
    block = parser.add_mutually_exclusive_group(required=True)
    block.add_argument("--block")
    block.add_argument("--recomputation", action="store_true")
    arguments = parser.parse_args()

    requests = os.fdopen(arguments.requests, "rb")
    replies = os.fdopen(arguments.replies, "wb")

    # Whether this account can use the GPU, as "hello" is answered. serve() loads the block's
    # file only when it is asked to, after that answer has gone.
    available = torch.cuda.is_available()
    greeting = {
        "ok": available,
        "cuda": available,
        "gpu": torch.cuda.get_device_name(0) if available else None,
        "torch": torch.__version__,
    }

    launches = [0]
    if arguments.recomputation:
        # The recomputation is fp32 throughout, whatever torch's defaults allow.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if arguments.block:
        launches = count_triton_launches()
    serve(requests, replies, arguments.block, greeting, launches)


if __name__ == "__main__":
    main()
