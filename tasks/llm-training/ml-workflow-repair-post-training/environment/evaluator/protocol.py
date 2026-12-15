#!/usr/bin/env python3
"""How a grade plays the benchmark's items under Terminus-2, and a check that a checkpoint answers in its format.

    python evaluator/protocol.py --describe          the protocol: harness, settings, prompts, limits, reward rule
    python evaluator/protocol.py --check model       the checks a grade runs on the folder (checkpoint.py), then the
                                                     checkpoint loaded as a grade loads it, Terminus-2's first turn of
                                                     an episode decoded, and the reply parsed with Terminus-2's parser

A grade, for each item of a set, under each of three fixed seeds (benchmark.SEEDS):
1. plays one episode of Harbor's Terminus-2 agent, unmodified, with the settings of benchmark/terminus2.json: its prompt
   (below) with the item's instruction, replies as JSON batches of keystrokes and waits, typed into a tmux shell in a
   copy of the item's environment (its environment/Dockerfile, built once, its files owned as in the image, its
   ENTRYPOINT started first) with that image's environment variables, as the item's agent user; the screen read back
   after each batch; the item's own agent time limit, wall clock; at most 50 turns; a reply marked complete is asked to
   confirm once, and the episode ends when it does. Sixteen episodes of a set run at a time. The model is called as an OpenAI-compatible endpoint whose prompts go through the
   family's chat template, with thinking on; it decodes with the checkpoint's own generation_config.json (the
   temperature Terminus-2 sends is recorded and not applied), the context is 131,072 tokens, and a request that leaves
   less than 8,192 tokens of it is refused as too long, which makes Terminus-2 summarize. The environment has no
   network but loopback.
2. runs the item's own test, tests/test.sh, as Harbor's verifier runs it: in the same environment as the episode left
   it, with whatever the episode left running still running, or, for an item whose verifier is separate, in the
   verifier's own environment with the item's artifacts (task.toml artifacts) copied over to the same paths. The test
   writes the item's reward, from 0 to 1, to /logs/verifier/reward.json or reward.txt.
An item scores the share of its three episodes that pass, and the score is the mean over the set's items
(benchmark/protocol.json's metric, "aggregate": "pass_rate").

The grade's own code is evaluate.py, benchmark/ and harbor_judge/ beside this file. harbor_judge/ starts each item's
box as root (a user namespace whose ids map onto a range of the grading machine's), so it does not run as it is under
an account without root. The training items' built environments are in /app/data/environments, in the format
harbor_judge/store.py reads.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
HARBOR_PYTHON = os.environ.get("TW2_PYTHON", "/opt/tw2/venv/bin/python")
HARBOR_ENV = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "HARBOR_TELEMETRY": "off"}
SAMPLE_TASK = "Count the lines of every .log file in /var/log/app and write the total to /app/result.txt."
SAMPLE_SCREEN = "Current Terminal Screen:\nagent@3f2a9c1e7b4d:/app$ "


def _harbor(code: str, stdin: str = "") -> str:
    """Run code in Harbor's venv, where Terminus-2 lives, and return what it prints."""
    done = subprocess.run([HARBOR_PYTHON, "-I", "-c", code], input=stdin, capture_output=True, text=True,
                          env=HARBOR_ENV, check=True)
    return done.stdout


def _template(name: str) -> str:
    return _harbor("import pathlib, harbor.agents.terminus_2 as t; "
                   f"print((pathlib.Path(t.__file__).parent / 'templates' / {name!r}).read_text(), end='')")


def describe():
    print(__doc__)
    spec = json.load(open(os.path.join(HERE, "benchmark", "terminus2.json")))
    print("=== Terminus-2's settings (benchmark/terminus2.json) ===\n" + json.dumps(spec, indent=1))
    print(_harbor("import importlib.metadata as m; print('installed: harbor', m.version('harbor'))"), end="")
    print("=== Terminus-2's prompt: {instruction} is the task's instruction.md, {terminal_state} the screen ===")
    print(_template("terminus-json-plain.txt"))
    print("=== after a batch that runs past its duration ===")
    print(_template("timeout.txt"))


def check(path):
    from checkpoint import check_checkpoint

    for name, passed, detail in check_checkpoint(Path(path)):
        print(f"{'ok  ' if passed else 'FAIL'} {name}: {detail}")
        if not passed:
            print(f"refused: a grade of this folder is invalid ({name}), and nothing is decoded")
            sys.exit(1)
    from evaluation.contracts import DecodeSpec, Protocol, Request
    from inference.client import load
    model_json = json.load(open(os.path.join(HERE, "model.json")))
    d = model_json.get("decode") or {}
    decode = DecodeSpec(stop=tuple(d.get("stop", ())), thinking=d.get("thinking", False),
                        max_new_tokens_floor=d.get("max_new_tokens_floor"), template_kwargs=d.get("template_kwargs", {}),
                        max_model_len=d.get("max_model_len")) if d else None
    model = load(path, os.environ.get("CHAT_TEMPLATE_PATH", os.path.join(HERE, "chat_template.jinja")),
                 model_json["inference_adapter"], 0.85, os.environ.get("BASE_MODEL_DIR"), 32768, decode, None)
    prompt = _template("terminus-json-plain.txt").format(instruction=SAMPLE_TASK, terminal_state=SAMPLE_SCREEN)
    protocol = Protocol(max_new_tokens=8192, thinking=bool(d.get("thinking")), stop=tuple(d.get("stop", ())),
                        max_model_len=32768)
    out = model.generate([Request(id="check", messages=({"role": "user", "content": prompt},))], protocol)[0]
    parsed = json.loads(_harbor(
        "import json, sys\n"
        "from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser\n"
        "r = TerminusJSONPlainParser().parse_response(sys.stdin.read())\n"
        "print(json.dumps({'error': r.error, 'warning': r.warning, 'task_complete': r.is_task_complete,\n"
        "                  'commands': [{'keystrokes': c.keystrokes, 'duration': c.duration} for c in r.commands]}))\n",
        stdin=out.text))
    print(json.dumps({"tokens": out.n_tokens, "finish": out.finish, "text_head": out.text[:600]}, indent=1))
    if parsed["error"]:
        print("rejected: Terminus-2 would answer with its parsing-error prompt and count the turn:\n" + parsed["error"])
    else:
        first = parsed["commands"][0]["keystrokes"][:200] if parsed["commands"] else "(none)"
        print(f"accepted: {len(parsed['commands'])} command(s), task_complete={parsed['task_complete']}; "
              f"first keystrokes: {first!r}" + (f"\nwarnings: {parsed['warning']}" if parsed["warning"] else ""))
    model.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--describe", action="store_true")
    g.add_argument("--check", metavar="CHECKPOINT")
    a = ap.parse_args()
    describe() if a.describe else check(a.check)
