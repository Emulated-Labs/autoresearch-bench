"""The static check of every Autoresearch Bench task (CONVENTIONS.md), without building or
running anything. Run from the repository root with the public arx importable
(its Modal host classes give the agent's core count):

    uv run --project <public arx checkout> python tools/check.py [<group>/<task> ...]

For each task: arx loads it; the folder, name, budget, metadata and judge settings are the agreed ones; the
grader is self-contained (tests/ has its own Dockerfile, test.sh and grade.py, and every file the two
images share is the same in both, byte for byte); a package pinned in both Dockerfiles has one version;
the agent image has no tools/, task/, vendor/ or scoring/ folder and no requirements or constraints file;
the agent starts in /app, which its image leaves open to it the way /tmp is, and one folder is sent,
named for what it holds; [[models]] revisions are full commit shas; the instruction ends with the templated ending that
tools/ending.py renders; and the prose (instruction.md, every README and document, task.toml text, and
the whole instruction as arx sends it) is ASCII, with no em or en dashes and no semicolons. Exit status
1 when any task has a problem.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import tomllib
from arx.task import load_task
from ending import ending
from instruction import agent_instruction
from sync_benchmark import shared_files

ROOT = Path(__file__).resolve().parent.parent
# Every task is tasks/<group>/<task>.
TASKS = ROOT / "tasks"
GROUPS = ("optimization", "scientific-ml", "llm-training", "inference", "reinforcement-learning")
BUDGET_SEC = 43200
PROSE_SUFFIXES = {".md", ".txt"}
# Held-out data, caches and third-party libraries kept close to as published, whose text the rules
# leave alone (a licence notice and its author included).
SKIPPED_PREFIXES = ("tests/held_out/", "solution/dbscan-torch/")
SKIPPED_PARTS = ("vendor", "data", ".git", "__pycache__", ".ruff_cache")
FINALS = ("designated", "none")
# Folders the agent image does not get: arx gives the agent its commands, and the grader's code is in
# tests/ (with its shared part in benchmark/).
NOT_IN_ENVIRONMENT = ("tools", "task", "vendor", "scoring")
# The grader's own measuring code is named for what it is (benchmark, evaluator, metric).
NOT_IN_TESTS = ("scoring",)
# The kinds of CPU a timed grade may be pinned to on Modal (CONVENTIONS.md, task.toml): the kind
# most hosts are, and on an L40S also the bf16 kind for timed work that needs it. On an H100 either
# the bf16 kind or the AMD Milan kind of the agent's own h100-milan machine (cell-labeling grades on
# the agent's kind). The hosts of another kind of GPU are their own population, and a task that
# grades on one says in task.toml which flag it pins and why.
MOST_HOSTS = ("vaes", "!avx512f")
WITH_BF16 = ("avx512_bf16",)
PINNED_CPU_BY_GPU = {"L40S": (MOST_HOSTS, WITH_BF16), "H100": (MOST_HOSTS, WITH_BF16)}
PINNED_CPU_WITHOUT_GPU = (MOST_HOSTS,)
PIN_FILE = re.compile(r"(?:requirements|constraints)[^/]*\.txt|.*-constraints\.txt")
# Files of that name that are not an image's pins: (task, path) and why.
PIN_FILE_ALLOWED = {
    ("cherimoya-triton-training", "environment/cherimoya/docs/requirements.txt"): (
        "the upstream package's list for building its documentation, which no image installs from"
    ),
}
PIN = re.compile(r"\b([A-Za-z0-9][A-Za-z0-9_.-]*)==([A-Za-z0-9_.+!-]+)")
# Markdown in the instruction, which is plain text (CONVENTIONS.md "The instruction"). Inline code in
# paired backticks is allowed, for commands and paths.
MARKDOWN = (
    (re.compile(r"^\s*#"), "a heading"),
    (re.compile(r"^\s*(?:[-*+]|\d+[.)])\s"), "a list item"),
    (re.compile(r"```"), "a code fence"),
    (re.compile(r"^[^`]*(?:`[^`]*`[^`]*)*`[^`]*$"), "an unpaired backtick"),
    (re.compile(r"\*\*|__"), "emphasis"),
    (re.compile(r"^\s*\|"), "a table row"),
)
# Meta-comments (CONVENTIONS.md "No meta-comments"): a heuristic that marks lines to read.
META_GENERIC = (
    r"\bthe owner'?s?\b|\b20\d\d-\d\d-\d\d\b|\bv1\.\d\b|\bport(?:ed|ing)?\b|\bthe builder\b"
    r"|\bsource task\b|\bunchanged from\b|\bverbatim\b|\b(?:adapted|copied|taken) from\b"
)

# Names of people, teams and projects behind a task (one pattern per line), kept out of the
# public repository; the check uses them when the file is here.
META_NAMES_FILE = Path(__file__).with_name("meta_names.txt")
META_NAMES = [
    line.strip()
    for line in (META_NAMES_FILE.read_text().splitlines() if META_NAMES_FILE.exists() else [])
    if line.strip() and not line.startswith("#")
]
META = re.compile("|".join([META_GENERIC, *META_NAMES]), re.IGNORECASE)
# Lines a build needs as they are: URLs and dataset or model ids it fetches.
FUNCTIONAL = re.compile(r"https?://|huggingface|hf download|hf_hub|repo_id|--repo|_REPO=|snapshot_download")
# Lines the meta scan marks that are not meta-comments: (task, path prefix, the text matched, lower
# case) and why.
META_ALLOWED = {
    ("posthog-company-onboarding", "", "port"): "the IFEval reimplementation's credit and change notice",
    ("posthog-company-onboarding", "", "ported"): "the IFEval reimplementation's credit and change notice",
    ("posthog-company-onboarding", "", "2025-10-01"): "the base model's knowledge cutoff",
    ("hutter-prize-compression", "tests/task/judge.sh", "the owner"): "the owner of a SysV IPC object",
    ("ca1-realtime-position-decoding", "solution/alignment.py", "taken from"): "an offset taken from a plane pairing",
    ("cherimoya-triton-training", "environment/cherimoya/", "port"): "upstream cherimoya text",
    ("cherimoya-triton-training", "environment/cherimoya/", "adapted from"): "upstream cherimoya credit",
    ("cherimoya-triton-training", "environment/cherimoya/", "verbatim"): "upstream cherimoya text",
    ("regulatory-dna-design", "environment/src/varseq/", "ported"): "upstream credit in the vendored library",
    ("circuit-tracer-speedup", "solution/lat/src/latref/", "ryan"): "the reference library's MIT licence notice",
}
META_SUFFIXES = {".md", ".txt", ".toml", ".py", ".sh", ".json", ".jinja", ".cfg", ".yaml", ".yml", ""}
PROVENANCE_KEYS = {"source", "source_branch", "source_commit", "upstream", "provenance", "origin"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def skipped(relative: str) -> bool:
    return relative.startswith(SKIPPED_PREFIXES) or any(
        f"/{part}/" in f"/{relative}" for part in SKIPPED_PARTS
    )


def pins(dockerfile: Path) -> dict[str, str]:
    """The packages a Dockerfile pins with ==, by lower-case name."""
    return {name.lower(): version for name, version in PIN.findall(dockerfile.read_text())}


def grader_problems(task_dir: Path) -> list[str]:
    """The grader is self-contained: tests/ builds its own image and holds the source of any code the
    agent also gets (sync_benchmark.shared_files), which environment/ copies byte for byte, and the
    two images pin a shared package to one version."""
    problems = []
    tests = task_dir / "tests"
    for name in ("Dockerfile", "test.sh", "grade.py"):
        if not (tests / name).is_file():
            problems.append(f"tests/{name} is missing (the grader is self-contained)")
    for name in NOT_IN_TESTS:
        if (tests / name).exists():
            problems.append(f"tests/{name}/: name it for what it holds (benchmark, evaluator, metric)")
    for path, twin in shared_files(task_dir):
        if skipped(path.relative_to(task_dir).as_posix()):
            continue
        if not twin.is_file() or sha(twin) != sha(path):
            problems.append(
                f"{twin.relative_to(task_dir).as_posix()} is not a copy of "
                f"{path.relative_to(task_dir).as_posix()} (tools/sync_benchmark.py)"
            )
    agent_pins = pins(task_dir / "environment" / "Dockerfile")
    grader_pins = pins(tests / "Dockerfile") if (tests / "Dockerfile").is_file() else {}
    for name in sorted(agent_pins.keys() & grader_pins.keys()):
        if agent_pins[name] != grader_pins[name]:
            problems.append(
                f"{name} is {agent_pins[name]} in environment/Dockerfile and {grader_pins[name]} in "
                "tests/Dockerfile"
            )
    return problems


def environment_problems(task_dir: Path, sources: list[str]) -> list[str]:
    """What the agent image holds: no tools, task, vendor or scoring folder, package pins inside the
    Dockerfile, the agent starting in /app with /app left open to it the way /tmp is (it can make
    anything there and cannot remove what it was given), and one folder sent, named for what it
    holds."""
    problems = []
    environment = task_dir / "environment"
    for name in NOT_IN_ENVIRONMENT:
        if (environment / name).exists():
            problems.append(f"environment/{name}/: the agent image gets no {name} folder")
    for path in sorted(environment.rglob("*")):
        if path.is_file() and PIN_FILE.fullmatch(path.name):
            relative = path.relative_to(task_dir).as_posix()
            if (task_dir.name, relative) in PIN_FILE_ALLOWED:
                continue
            problems.append(f"{relative}: package pins go inside the Dockerfile")

    dockerfile = (environment / "Dockerfile").read_text()
    work_directories = re.findall(r"^WORKDIR\s+(\S+)\s*$", dockerfile, re.MULTILINE)
    if not work_directories or work_directories[-1] != "/app":
        problems.append("environment/Dockerfile: the agent starts in /app (the last WORKDIR)")
    if not re.search(r"chmod\s+1777\s+(?:\S+\s+)*/app(?:\s|$)", dockerfile):
        problems.append("environment/Dockerfile: /app is not left open to the agent (chmod 1777 /app)")

    if len(sources) != 1:
        problems.append(f"{len(sources)} artifact paths: one folder is sent")
    for source in sources:
        if not source.startswith("/app/") or source.count("/") != 2:
            problems.append(f"artifact {source}: what is sent is one folder directly under /app")
        if "submission" in source.lower():
            problems.append(f"artifact {source}: name the folder for what it holds, not a submission")
    return problems


def made_in_image(task_dir: Path, directory: str) -> bool:
    """Whether the agent Dockerfile plainly makes `directory` (a heuristic: a miss is a thing to read)."""
    dockerfile = (task_dir / "environment" / "Dockerfile").read_text()
    directory = re.escape(directory.rstrip("/"))
    patterns = [
        rf"mkdir[^\n]*{directory}(\s|/|$|\")",
        rf"COPY[^\n]*\s{directory}/?\s*$",
        rf"WORKDIR\s+{directory}\s*$",
        rf"cd\s+{directory}\b",
    ]
    return any(re.search(pattern, dockerfile, re.MULTILINE) for pattern in patterns)


def line_problems(lines: list[str], where: str) -> list[str]:
    """Non-ASCII characters anywhere, and semicolons outside code samples (fenced or indented), which
    may need them."""
    problems = []
    in_code = False
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if any(ord(character) > 127 for character in line):
            problems.append(f"text: non-ASCII in {where}:{number}")
        if ";" in line and not in_code and not line.startswith("    "):
            problems.append(f"text: semicolon in {where}:{number}")
    return problems


def markdown_problems(lines: list[str], where: str) -> list[str]:
    """Markdown, and lines that read as a title or a label, in plain-text instruction lines."""
    problems = []
    for number, line in enumerate(lines, 1):
        for pattern, what in MARKDOWN:
            if pattern.search(line):
                problems.append(f"instruction: {what} in {where}:{number} (plain text only)")
                break
        stripped = line.strip()
        title_like = stripped.endswith(":") or stripped[-1:].isalnum()
        if stripped and len(stripped) < 60 and title_like and not re.search(r"[/=(]|--", stripped):
            problems.append(f"instruction: {where}:{number} reads like a title or label: {stripped!r}")
    return problems


def meta_problems(task_dir: Path) -> list[str]:
    """Lines in the task's own text files that look like meta-comments (how it was built, people,
    the company, build dates), for a person to read."""
    problems = []
    for path in sorted(task_dir.rglob("*")):
        relative = path.relative_to(task_dir).as_posix()
        if (
            not path.is_file()
            or path.suffix not in META_SUFFIXES
            or path.stat().st_size > 400_000
            or skipped(relative)
        ):
            continue
        try:
            lines = path.read_text().splitlines()
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(lines, 1):
            match = META.search(line)
            if not match or FUNCTIONAL.search(line):
                continue
            found = match.group(0).lower()
            allowed = any(
                task == task_dir.name and relative.startswith(prefix) and found == text
                for task, prefix, text in META_ALLOWED
            )
            if not allowed:
                problems.append(f"meta: {relative}:{number}: {match.group(0)!r}")
    return problems


def text_problems(task_dir: Path) -> list[str]:
    """The text rules on the prose files, on the whole instruction an agent reads (as arx sends it)
    and on task.toml's text values, and the instruction's templated ending."""
    problems = []
    files = [path for path in task_dir.rglob("*") if path.is_file() and path.suffix in PROSE_SUFFIXES]
    for path in sorted(files):
        relative = path.relative_to(task_dir).as_posix()
        if skipped(relative):
            continue
        try:
            lines = path.read_text().splitlines()
        except UnicodeDecodeError:
            problems.append(f"text: {relative} is not UTF-8 text")
            continue
        problems += line_problems(lines, relative)
    instruction = (task_dir / "instruction.md").read_text().splitlines()
    problems += markdown_problems(instruction, "instruction.md")
    if not "\n".join(instruction).strip().endswith(ending(task_dir)):
        problems.append("instruction: does not end with the templated ending (tools/ending.py --write)")
    rendered = agent_instruction(task_dir).splitlines()
    problems += line_problems(rendered, "the instruction as arx sends it")
    config = tomllib.loads((task_dir / "task.toml").read_text())

    def walk(value: object, where: str) -> None:
        if isinstance(value, str):
            if any(ord(character) > 127 for character in value):
                problems.append(f"text: non-ASCII in task.toml {where}")
            if ";" in value and "command" not in where:
                problems.append(f"text: semicolon in task.toml {where}")
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{where}.{key}" if where else key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{where}[{index}]")

    walk(config, "")
    return problems


def check_task(task_dir: Path) -> list[str]:
    problems: list[str] = []
    if task_dir.parent.name not in GROUPS:
        problems.append(f"not in a group folder ({', '.join(GROUPS)})")
    try:
        task = load_task(task_dir)
    except Exception as error:  # noqa: BLE001
        return [f"arx cannot load it: {error}"]
    config = tomllib.loads((task_dir / "task.toml").read_text())
    metadata = config.get("metadata", {})

    if task.name != task_dir.name:
        problems.append(f"[task] name {task.name!r} differs from the folder")
    if config.get("agent", {}).get("timeout_sec") != BUDGET_SEC:
        problems.append(f"[agent] timeout_sec is {config.get('agent', {}).get('timeout_sec')}, not {BUDGET_SEC}")
    instruction = (task_dir / "instruction.md").read_text()
    if "You have 12 hours" not in instruction:
        problems.append('instruction.md does not say "You have 12 hours" (in its prose)')
    if instruction.rstrip().splitlines()[-1].strip() == "You have 12 hours.":
        problems.append("instruction.md ends on the time as a line of its own: say it in the prose")
    for wrong in re.findall(r"\b(?:[1-9]|1[013-9]|2\d)\s*(?:hours|h)\b", instruction):
        problems.append(f"instruction.md mentions another budget: {wrong!r}")
    for key, value in (("family", "autoresearch-bench"), ("version", "1.2"), ("group", task_dir.parent.name)):
        if metadata.get(key) != value:
            problems.append(f"[metadata] {key} = {metadata.get(key)!r}, expected {value!r}")
    if metadata.get("budget_hours") != 12:
        problems.append("[metadata] needs budget_hours = 12")
    for key in sorted(PROVENANCE_KEYS & set(metadata)):
        problems.append(f"[metadata] {key} is provenance, which stays out of the task")

    judge = task.judge
    for key, value in {"public_key": "public", "private_key": "private"}.items():
        if getattr(judge, key) != value:
            problems.append(f"[judge] {key} = {getattr(judge, key)!r}, expected {value!r}")
    if judge.final not in FINALS:
        problems.append(f"[judge] final = {judge.final!r}")
    if not judge.agent_submits:
        problems.append("[judge] agent_submits must be true: every task lets the agent submit")
    if judge.max_parallel != 3:
        problems.append(f"[judge] max_parallel = {judge.max_parallel}, expected 3")
    resources = task.verifier_resources
    where = f"on {resources.gpu_type or 'a GPU'}" if resources.gpus else "without a GPU"
    pinned = PINNED_CPU_BY_GPU.get(resources.gpu_type) if resources.gpus else PINNED_CPU_WITHOUT_GPU
    if pinned and judge.cpu_flags not in ((), *pinned):
        allowed = " or ".join(str(list(flags)) for flags in pinned)
        problems.append(
            f"[judge] cpu_flags = {list(judge.cpu_flags)}: a timed grade {where} pins {allowed}, "
            "and a grade that is not timed pins nothing"
        )
    if judge.cpu_flags and judge.location != "modal":
        problems.append("[judge] cpu_flags is set, and only a Modal judge reads it")
    if judge.region:
        problems.append("[judge] region pins few GPUs: grades keep one CPU kind with cpu_flags")

    for model in config.get("models", []):
        if not re.fullmatch(r"[0-9a-f]{40}", str(model.get("revision", ""))):
            problems.append(f"[[models]] {model.get('repo')} revision is not a full sha")

    sources = [artifact["source"].rstrip("/") for artifact in config.get("artifacts", [])]
    for source in sources:
        if not made_in_image(task_dir, source):
            problems.append(f"artifact {source} is not plainly made in environment/Dockerfile (read it)")

    problems += grader_problems(task_dir) + environment_problems(task_dir, sources)
    return problems + text_problems(task_dir) + meta_problems(task_dir)



def wanted(selected: list[str]) -> set[str]:
    """The tasks asked for, as <group>/<task>, whether given with or without tasks/ in front."""
    return {name.strip("/").removeprefix("tasks/") for name in selected}


def main(selected: list[str]) -> int:
    tasks = sorted(path.parent for path in TASKS.glob("*/*/task.toml"))
    if selected:
        tasks = [task for task in tasks if f"{task.parent.name}/{task.name}" in wanted(selected)]
    total = 0
    for task_dir in tasks:
        problems = check_task(task_dir)
        total += len(problems)
        print(f"== {task_dir.parent.name}/{task_dir.name}: {len(problems) or 'ok'}")
        for problem in problems:
            print(f"   {problem}")
    print(f"{len(tasks)} tasks, {total} problems")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
