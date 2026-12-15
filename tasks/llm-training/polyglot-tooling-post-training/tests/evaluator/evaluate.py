#!/usr/bin/env python3
"""Evaluate a checkpoint. Packaged into a task as /app/evaluate.py, and the judge runs this same
file.

One set, the agent's usual call:

    python evaluate.py --model-path <dir> --items <jsonl> [--answers <jsonl>] [--limit N]
                       [--out result.json] [--template-path <jinja>] [--seeds N]
                       [--gpu-memory-utilization F]

Several sets under one engine load, the judge's call (a load costs one to three minutes):

    python evaluate.py --model-path <dir> --set public=items.jsonl,answers.jsonl --out-dir <dir>
                       --seeds 1 --engine '<the engine settings, JSON>'

Seeds: each run decodes every set under one of the fixed seeds (evaluation/contracts.py), and
with --seeds N the result is the mean over the first N of them
(the judge runs one unless the task's spec.json says otherwise). A checkpoint whose generation
config makes it decode greedily runs once, since its seed changes nothing. With more than one seed,
each run's full result is also written next to the mean (<set>.seed<S>.json under --out-dir).

The engine (inference/engine_settings.py, engine.json next to this file): how vLLM runs, its memory
share, CUDA graphs or eager mode, its sequence cap and how many engines, never what it decodes; for a
TPU family, vllm-tpu across the chips, with no seed per request (vllm-tpu takes none). The
judge passes the settings it resolved (--engine); without them this file resolves its own, the
family's engine.json for the GPU found under its "agent" settings, then ENGINE_SETTINGS, then
--gpu-memory-utilization.

An image that keeps the engine in a Python of its own, off the agent's PATH (a TPU image's vllm-tpu, in a venv the
agent's own installs can't touch), names that Python in ENGINE_PYTHON, and this file runs itself again under it,
once (ENGINE_PYTHON_ACTIVE).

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


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def mean_over_seeds(seeds: list[int], runs: list[dict]) -> dict:
    """One set's result over its runs, one per seed: the primary metric and every numeric metric are the
    mean over the runs. The details, the execution record and the per-item outputs are the first
    run's, and "seeds" holds each run's own numbers. A single run comes back as it is, with its
    seed recorded."""
    first = runs[0]
    per_seed = [
        {"seed": seed, "primary_metric": run["primary_metric"]["value"], "metrics": run["metrics"]}
        for seed, run in zip(seeds, runs, strict=True)
    ]
    if len(runs) == 1:
        return {**first, "seeds": {"seeds": seeds, "per_seed": per_seed}}
    primary = dict(first["primary_metric"])
    primary["value"] = round(sum(run["primary_metric"]["value"] for run in runs) / len(runs), 6)
    metrics = {
        key: round(sum(run["metrics"][key] for run in runs) / len(runs), 6)
        for key, value in first["metrics"].items()
        if _is_number(value) and all(_is_number(run["metrics"].get(key)) for run in runs)
    }
    return {
        **first,
        "primary_metric": primary,
        "metrics": metrics,
        "execution": _infra_over_runs(first["execution"], [run["execution"] for run in runs]),
        "seeds": {"seeds": seeds, "per_seed": per_seed,
                  "note": "details, execution and items are the first seed's run, but for the items lost to the "
                          "judge's machinery, which are counted over every run"},
    }


def _infra_over_runs(first: dict, executions: list[dict]) -> dict:
    """The first run's execution record with the items lost to the judge's machinery counted over every run, and the
    first engine failure any run recorded: a later seed's lost items make the grading a judge failure as the first's do."""
    execution = dict(first)
    if any("infra_errors" in e for e in executions):
        execution["infra_errors"] = sum(int(e.get("infra_errors") or 0) for e in executions)
        execution["infra_error_items"] = list(dict.fromkeys(i for e in executions for i in e.get("infra_error_items") or []))[:20]
    engine = next((e["engine_error"] for e in executions if e.get("engine_error")), None)
    if engine:
        execution["engine_error"] = engine
    return execution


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
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="the mean over this many of the fixed seeds (one when decoding greedily)",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--template-path",
        default=os.environ.get("CHAT_TEMPLATE_PATH") or str(HERE / "chat_template.jinja"),
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="the engine's share of the GPU's memory, over engine.json's (its \"agent\" settings: 0.85 unless the family says otherwise)",
    )
    parser.add_argument("--engine", default=None, help="the engine settings as a JSON object (the judge's)")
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


ENGINE_PYTHON_ACTIVE = "ENGINE_PYTHON_ACTIVE"  # set for the run under ENGINE_PYTHON, so it never runs again


def engine_python() -> None:
    """Run again under ENGINE_PYTHON where it is set and this isn't it: the same file, arguments and environment.
    Where it names the engine's Python, any other Python runs the wrong engine or none, whatever it has installed.
    "This isn't it" compares environments, not interpreter files: a venv's bin/python is a link to the base
    interpreter, which the agent's Python can share, so the running prefix is compared with the target's venv
    (the folder above its bin/)."""
    target = os.environ.get("ENGINE_PYTHON")
    if not target or os.environ.get(ENGINE_PYTHON_ACTIVE):
        return
    if os.path.realpath(sys.prefix) == os.path.realpath(Path(os.path.abspath(target)).parent.parent):
        return
    if not os.access(target, os.X_OK):
        raise SystemExit(f"ENGINE_PYTHON={target} is not a Python this image has")
    os.execve(target, [target, str(Path(__file__).resolve()), *sys.argv[1:]],
              {**os.environ, ENGINE_PYTHON_ACTIVE: "1"})


def main() -> int:
    engine_python()
    args = parse_args()

    # the packaged layout: both packages sit next to this file
    import benchmark

    from evaluation.contracts import DecodeSpec, final_eval_seeds, infra_record
    from inference.client import load
    from inference.engine_settings import backend_of, check, resolve

    # the packaged model file: the family's adapter and decode additions. A task packaged
    # before model files carried one has no model.json, and the benchmark's own values stand.
    spec = model_spec(HERE)
    decode = DecodeSpec.from_dict(spec)
    adapter = (spec or {}).get("inference_adapter") or benchmark.INFERENCE_ADAPTER
    tool_template = (
        str(HERE / "tool_chat_template.jinja") if spec and spec.get("tool_chat_template") else None
    )
    protocol = decode.apply(benchmark.PROTOCOL) if decode else benchmark.PROTOCOL
    last = {"gpu_memory_utilization": args.gpu_memory_utilization}
    if args.engine:  # the judge's, resolved (grader.py)
        given = check(json.loads(args.engine), "--engine")
        engine = {**given, **check({k: v for k, v in last.items() if v is not None}, "--gpu-memory-utilization",
                                   backend_of(given))}
        print(f"engine: {engine} (the judge's)", flush=True)
    else:
        resolved = resolve(HERE / "engine.json", side="agent", last=last)
        engine = resolved["settings"]
        print(f"engine: {engine} ({resolved['gpu'] or 'no GPU named'}; from "
              f"{sorted(set(resolved['sources'].values()))})", flush=True)
    model = load(
        args.model_path,
        args.template_path,
        adapter=adapter,
        processor_source=args.processor_source,
        max_model_len=protocol.max_model_len,
        decode=decode,
        tool_template_path=tool_template,
        engine=engine,
        template_bos=bool((spec or {}).get("template_bos", True)),
    )
    # printed once the checkpoint is loaded, because its max_new_tokens can lower the length
    effective = model.effective(benchmark.PROTOCOL)
    print(
        f"decode: context {effective.max_model_len} tokens, "
        f"at most {effective.max_new_tokens} new, bf16, special tokens kept, "
        f"stop {list(effective.stop)}, "
        f"thinking {'on' if effective.thinking else 'off'}, adapter {adapter}"
        + (f", model {spec['name']}" if spec else ""),
        flush=True,
    )
    print(
        f"sampling from {model.model_path}/generation_config.json: {model.sampling}"
        + (f", not used: {model.sampling_ignored}" if model.sampling_ignored else "")
        + (", no seed per request (vllm-tpu takes none)" if backend_of(engine) == "vllm-tpu"
           else ", one seed per request"),
        flush=True,
    )
    seeds = final_eval_seeds(args.seeds, model.sampling)
    print(
        f"seeds: {seeds}"
        + (" (decodes greedily, so one run)" if len(seeds) < args.seeds else ""),
        flush=True,
    )

    import atexit
    import traceback

    def end(code: int) -> None:
        """End the process for certain: the engine shut down, the registered exit handlers run (a
        benchmark's environment servers stop there), and the interpreter not asked to tear
        anything else down, because that teardown can fail to return and leave the engine
        holding the GPU, on the success path and on the failure path alike."""
        model.shutdown()
        atexit._run_exitfuncs()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)

    try:
        for name, items, answers in args.sets:
            runs = []
            for seed in seeds:
                model.set_run_seed(seed)
                result = benchmark.run(model, items, answers, limit=args.limit)
                # the items lost to the judge's machinery, counted from the results whatever loop the package runs
                result.execution.update(infra_record(result.items))
                if len(seeds) > 1:
                    print(f"seed {seed}:", flush=True)
                print_summary(name, result)
                runs.append(result.to_dict())
            combined = mean_over_seeds(seeds, runs)
            if len(seeds) > 1:
                print(f"mean over seeds {seeds}:", flush=True)
                print(json.dumps({"set": name, "primary_metric": combined["primary_metric"],
                                  "metrics": combined["metrics"]}))
            if args.out_dir:
                out = Path(args.out_dir) / f"{name}.json"
            elif args.out and name == "items":
                out = Path(args.out)
            else:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(combined, indent=1))
            if len(seeds) > 1:
                for seed, run in zip(seeds, runs, strict=True):
                    out.with_name(f"{out.stem}.seed{seed}.json").write_text(json.dumps(run, indent=1))
    except BaseException:  # noqa: BLE001  the failure is reported, then the process ends for certain
        traceback.print_exc()
        end(1)
    end(0)


if __name__ == "__main__":
    raise SystemExit(main())
