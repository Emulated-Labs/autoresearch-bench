"""The templated ending every task's instruction closes with, filled in from the task's task.toml: how
the work is graded (tools/templates/submitting.md), then tools/templates/ending.md with the time and the machine.
Under `[judge] final = "none"` no submission is the result and grades show only the report, so the
ending names no public score or score, and does not ask the agent to `choose` a submission. Run from the repository root with the public arx importable
(its Modal host classes give the agent's core count):

    uv run --project <public arx checkout> python tools/ending.py [--write] [<group>/<task> ...]

Without --write it prints each task's rendered ending. With --write it makes that ending the last
paragraphs of each instruction.md, in place of any closing paragraphs that already start the way
the templates do.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import tomllib

from arx.modal_hosts import host_class_for, sandbox_cores
from arx.task import load_task

ROOT = Path(__file__).resolve().parent.parent
# Every task is tasks/<group>/<task>.
TASKS = ROOT / "tasks"
SHARED = ROOT / "tools" / "templates"
NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 8: "eight"}
OPENINGS = ("To grade your work", "You have")


def agent_cores(task_dir: Path) -> int:
    """The CPU cores the agent's machine has: a run on Modal gets the task's cpus scaled by its host
    class (arx's own sandbox_cores), which is what nproc shows the agent. A TPU task runs on a Cloud
    TPU machine, not on Modal, and its container gets the task's cpus as they are."""
    config = tomllib.loads((task_dir / "task.toml").read_text())
    if config.get("environment", {}).get("tpu"):
        return int(config["environment"]["cpus"])
    task = load_task(task_dir)
    return sandbox_cores(task, host_class_for(task))


def machine(config: dict, cpus: int) -> str:
    """The agent's machine as the template's sentence names it: GPUs or TPU chips, CPUs, memory and
    network."""
    environment = config.get("environment", {})
    network = config.get("agent", {}).get("network_mode") or environment.get("network_mode") or "public"
    memory_gb = round(environment.get("memory_mb", 0) / 1024)
    gpus = int(environment.get("gpus", 0))
    internet = "no internet access" if network == "no-network" else "internet access"
    tpu = environment.get("tpu")
    if tpu:
        # A topology such as "2x2" is a grid of chips.
        chips = math.prod(int(side) for side in tpu["topology"].split("x"))
        count = NUMBERS.get(chips, str(chips))
        noun = "chip" if chips == 1 else "chips"
        return f"{count} Cloud TPU {tpu['type']} {noun}, {cpus} CPUs, {memory_gb} GB of memory, and {internet}"
    if gpus:
        kind = (environment.get("gpu_types") or ["GPU"])[0]
        count = NUMBERS.get(gpus, str(gpus))
        noun = "GPU" if gpus == 1 else "GPUs"
        return f"{count} NVIDIA {kind} {noun}, {cpus} CPUs, {memory_gb} GB of memory, and {internet}"
    return f"{cpus} CPUs, {memory_gb} GB of memory, no GPU, and {internet}"


def named(paths: list[str]) -> str:
    """The graded paths as a sentence lists them: "a", "a and b", "a, b and c"."""
    if len(paths) == 1:
        return paths[0]
    return ", ".join(paths[:-1]) + " and " + paths[-1]


def grading(config: dict) -> str:
    """The paragraph on how the work is graded, from tools/templates/submitting.md."""
    judge = config.get("judge", {})
    paths = [artifact["source"] for artifact in config.get("artifacts", [])]
    template = (SHARED / "submitting.md").read_text().strip()
    no_result = judge.get("final") == "none"
    # A box judge grades in its own container on the agent's machine, a Modal judge on another one.
    on_box = judge.get("location") == "box"
    return template.format(
        artifacts=named(paths),
        where="a separate container on this machine" if on_box else "a separate machine",
        max_parallel=judge.get("max_parallel", 1),
        shown="the grader's report" if no_result else "the public score and the grader's report",
        counts=""
        if no_result
        else (
            " Use `choose <id>` to pick the submission that counts, and its private score is your"
            " result. If you never choose, your submission with the best public score counts."
        ),
        each="grade" if no_result else "score",
    )


def ending(task_dir: Path) -> str:
    config = tomllib.loads((task_dir / "task.toml").read_text())
    hours = config["agent"]["timeout_sec"] / 3600
    hours_text = str(int(hours)) if hours == int(hours) else f"{hours:g}"
    closing = (SHARED / "ending.md").read_text().strip()
    closing = closing.format(hours=hours_text, machine=machine(config, agent_cores(task_dir)))
    return grading(config) + "\n\n" + closing


def with_ending(text: str, rendered: str) -> str:
    """The instruction with `rendered` as its last paragraphs, in place of closing paragraphs that
    already start the way the templates do."""
    paragraphs = text.strip().split("\n\n")
    while paragraphs and paragraphs[-1].startswith(OPENINGS):
        paragraphs = paragraphs[:-1]
    return "\n\n".join([*paragraphs, rendered]) + "\n"



def wanted(selected: list[str]) -> set[str]:
    """The tasks asked for, as <group>/<task>, whether given with or without tasks/ in front."""
    return {name.strip("/").removeprefix("tasks/") for name in selected}


def main(arguments: list[str]) -> None:
    write = "--write" in arguments
    selected = [argument for argument in arguments if argument != "--write"]
    tasks = sorted(path.parent for path in TASKS.glob("*/*/task.toml"))
    if selected:
        tasks = [task for task in tasks if f"{task.parent.name}/{task.name}" in wanted(selected)]
    for task_dir in tasks:
        rendered = ending(task_dir)
        if write:
            path = task_dir / "instruction.md"
            path.write_text(with_ending(path.read_text(), rendered))
        print(f"== {task_dir.parent.name}/{task_dir.name}\n{rendered}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
