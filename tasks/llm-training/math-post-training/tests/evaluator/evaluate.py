#!/usr/bin/env python3
"""Evaluate a checkpoint under the frozen decode. The grader runs this same file.

One set, the agent's usual call:

    python evaluate.py --model-path <dir> --items <jsonl> [--answers <jsonl>] [--limit N]
                       [--out result.json] [--template-path <jinja>]

Several sets under one engine load, the grader's call (a load costs one to three minutes):

    python evaluate.py --model-path <dir> --set public=items.jsonl,answers.jsonl
                       --set private=items.jsonl,answers.jsonl --out-dir <dir>

The benchmark is the `benchmark` package next to this file, importable because Python puts the
directory of the script it runs first on the import path. Prints the primary metric and the other
metrics per set, and writes each full result (envelope plus per-item outputs) as JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_set(spec: str) -> tuple[str, str, str | None]:
    """ "name=items_path[,answers_path]" as a (name, items, answers) triple."""
    name, _, paths = spec.partition("=")
    if not name or not paths:
        raise argparse.ArgumentTypeError(f"expected name=items[,answers], got {spec!r}")
    items, _, answers = paths.partition(",")
    return name, items, answers or None


def print_summary(name: str, result: object) -> None:
    execution = {key: value for key, value in result.execution.items() if key != "settings"}
    summary = {
        "set": name,
        "primary_metric": result.primary_metric,
        "metrics": result.metrics,
        "execution": execution,
    }
    print(json.dumps(summary))
    for category, counts in result.details.get("per_category", {}).items():
        accuracy = counts["correct"] / max(1, counts["n"])
        print(f"  {category:26s} {counts['correct']:5d}/{counts['n']:<5d} {accuracy:.4f}")


def model_spec(here: Path) -> dict | None:
    """The packaged model.json next to this file, or None for a task packaged without one."""
    path = here / "model.json"
    return json.loads(path.read_text()) if path.is_file() else None


def parse_args() -> argparse.Namespace:
    """The command line. `--items` names the single set (written to `--out`), each `--set` adds a
    named set (written under `--out-dir`), and at least one of the two is required. The sets to
    evaluate are returned as `args.sets`, the single set first."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--items")
    parser.add_argument("--answers", default=None)
    parser.add_argument("--set", action="append", type=parse_set, default=[], dest="sets")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--template-path",
        default=os.environ.get("CHAT_TEMPLATE") or str(HERE / "chat_template.jinja"),
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument(
        "--processor-source",
        default=os.environ.get("BASE_MODEL_DIR"),
        help="dir whose processor config is borrowed when the checkpoint has none",
    )
    args = parser.parse_args()

    if args.items:
        args.sets = [("items", args.items, args.answers)] + args.sets
    if not args.sets:
        parser.error("give --items or at least one --set")
    return args


def main() -> int:
    args = parse_args()

    # the packaged layout: both packages sit next to this file
    import benchmark

    from evaluation.contracts import DecodeSpec
    from inference.client import load

    # the packaged model file: the family's adapter and decode additions. Without a model.json
    # the benchmark's own values stand.
    spec = model_spec(HERE)
    decode = DecodeSpec.from_dict(spec)
    adapter = (spec or {}).get("inference_adapter") or benchmark.INFERENCE_ADAPTER
    tool_template = (
        str(HERE / "tool_chat_template.jinja") if spec and spec.get("tool_chat_template") else None
    )
    protocol = decode.apply(benchmark.PROTOCOL) if decode else benchmark.PROTOCOL
    print(
        f"decode: context {protocol.max_model_len} tokens, at most {protocol.max_new_tokens} new, "
        f"greedy, bf16, special tokens kept, stop {list(protocol.stop)}, "
        f"thinking {'on' if protocol.thinking else 'off'}, adapter {adapter}"
        + (f", model {spec['name']}" if spec else ""),
        flush=True,
    )
    model = load(
        args.model_path,
        args.template_path,
        adapter=adapter,
        gpu_memory_utilization=args.gpu_memory_utilization,
        processor_source=args.processor_source,
        max_model_len=protocol.max_model_len,
        decode=decode,
        tool_template_path=tool_template,
    )

    import atexit
    import traceback

    def end(code: int) -> None:
        """End the process for certain: the engine shut down, the registered exit handlers run (a
        benchmark's environment servers stop there), and the interpreter not asked to tear
        anything else down, because a teardown that does not return would leave the engine holding
        the GPU, on the success path and on the failure path alike."""
        model.shutdown()
        atexit._run_exitfuncs()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)

    try:
        for name, items, answers in args.sets:
            result = benchmark.run(model, items, answers, limit=args.limit)
            print_summary(name, result)
            if args.out_dir:
                out = Path(args.out_dir) / f"{name}.json"
            elif args.out and name == "items":
                out = Path(args.out)
            else:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result.to_dict(), indent=1))
    except BaseException:  # noqa: BLE001  the failure is reported, then the process ends for certain
        traceback.print_exc()
        end(1)
    end(0)


if __name__ == "__main__":
    raise SystemExit(main())
