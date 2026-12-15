"""HumanEval: loading, prompts, extraction, sandboxed execution and scoring. Nothing in this file
touches a model.

The items are HumanEval as EvalPlus publishes it: 163 problems (category humaneval), each with
the test battery EvalPlus publishes, which is the original tests plus its extra inputs. A task
deals them into the items a grade measures on and the items the agent holds. An item is scored
by pass@1: the published battery is run once against the model's solution. The battery is stored
and executed exactly as published, so the numbers are EvalPlus's, and it needs numpy, which
every image that runs this package has. The code also reads items in the other style EvalPlus
publishes (a request for a function by name, as MBPP's are), and no task's files hold one.

Extraction, the part that must survive a base model that follows no instructions: the solution is
the first fenced code block when the output has one, otherwise the raw text truncated at the first
top-level statement after the wanted function (the HumanEval stop-word convention). A solution
that already defines the entry point is used as it stands, with the prompt's own import lines
prepended, and one that does not is treated as a continuation of the prompt, which is what a base
model produces for both prompt styles. A solution that does not compile is shortened line by line
until it does, which rescues an output cut off by the token cap, and what survives is reduced to
its definitions, imports and module constants, so that the self-tests a base model likes to append
are not executed by the grading.

Execution keeps the battery away from the code it tests. The solution was written by the model
being measured, and the battery holds every expected result, so the two never share a process.
The solution is loaded in a process of its own (the worker), which does one thing: it answers
calls of the wanted function, sent to it over a pipe, with the value the function returned. The
battery runs in the caller's process, with a stand-in for the function that sends each call to
the worker and reads the value back. So the solution never sees an expected result or the code
that compares, and nothing it does to its own interpreter (ending it, replacing a builtin,
reading a caller's frame) reaches the verdict: the only thing it can give is its return values.
Values cross the pipe as JSON of plain Python data and are rebuilt by the caller, never unpickled.

A grade runs as root in a container of its own. The worker is therefore demoted to an
unprivileged account when the caller is root, started in a fresh directory with a minimal
environment and none of the caller's open files, limited in address space, file size and process
count, and killed by process group when the problem's time limit passes. Under root, each
problem's directories are made inside one folder that only root can write (SANDBOX_PARENT), so
the account can neither rename nor replace them, whatever the temporary folder's own mode is.

When a problem is over, everything the account still runs is ended before the next problem's
files are written (end_account). One kill of every process of the account is sent first, before
anything is listed, by a child that has taken the account's ids and signals -1, so no process
can slip between a listing and a kill. The account could stop or kill that child, so the caller
waits for it for KILL_WAIT_SECONDS at most and then kills it as root. Then the caller looks, and
root kills each process it still finds under the account, which is what ends them when the child
did not get its kill out. A
process is still there when its status lists the account and it is not a zombie with one thread:
a process whose first thread has ended while another runs is listed as a zombie with more than
one thread, and it is running. The caller waits up to GONE_WAIT_SECONDS for what was killed to be
gone, and raises SandboxFault when something is left. That is a fault of the grading machine and
never a verdict on the model: the measurement stops, and a grade fails and can be run again.

The account change keeps the worker out of everything the caller has closed to other accounts,
and closing them is the caller's part: a grade leaves its own folder (the hidden items and their
answers), the submitted checkpoint's folder and the folder it writes its results to readable and
writable by root alone before it measures anything, and checks that the unprivileged account is
refused there. The time limit is one number for every problem, several times what the slowest
correct solution takes, so it stops a solution that hangs and decides nothing else, whatever
machine a grade runs on. The sandbox is a privilege and resource boundary inside one container,
not a network or a kernel boundary.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import pwd
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The time a solution gets for one problem, which every item carries. It is there to stop a
# solution that hangs, so it is well above what a correct solution takes, the slow ones included:
# the slowest reference solution runs for about 12 seconds, and the base model's own way of
# solving one problem (the n-th prime Fibonacci number, by trial division) for 7 to 13. Under a
# limit near those times the same solution would pass on a faster machine and time out on a
# slower one.
TIME_LIMIT_SECONDS = 45.0
# What one set may spend in the sandbox in all. It bounds the time a grade spends on a model whose
# solutions hang: it is the time limit 26 times over, with 30 seconds to spare, so only a set in
# which more than 26 solutions run to the limit spends it. The solutions after that are failures.
SET_EXECUTION_BUDGET_SECONDS = 1200.0
MEMORY_LIMIT_BYTES = 4 * 2**30
FILE_LIMIT_BYTES = 64 * 2**20
PROCESS_LIMIT = 64
DETAIL_CHARACTERS = 300
REPAIR_LINES = 50
UNPRIVILEGED_USER = "nobody"
FALLBACK_USER_ID = 65534
# The longest reply the caller reads from a worker. Reading without a bound would let a solution
# fill the caller's memory, and the bound has to clear every honest answer.
REPLY_LIMIT_BYTES = 64 * 2**20
# Where each problem's directories are made when the caller is root: a folder of root's that no
# other account can write, under folders of root's, so nothing in it can be renamed or replaced by
# the account the solutions run as.
SANDBOX_PARENT = "/var/lib/humaneval-sandbox"
# How long the child that kills the account's processes may take. It runs under the account, which
# could stop it, so the caller never waits longer than this for it.
KILL_WAIT_SECONDS = 1.0
# How long what was killed may take to be gone. A killed program is not gone at once, and one that
# is still listed after this long is a fault of the machine.
GONE_WAIT_SECONDS = 60.0
LOOK_PAUSE_SECONDS = 0.05
# What that child runs: it takes the account's ids, so that -1 means every process of the account
# and nothing else, and sends one kill to all of them. It exits 0 only when the kill went out.
KILL_ALL = """import os
import signal
import sys

os.setgroups([])
os.setgid(int(sys.argv[2]))
os.setuid(int(sys.argv[1]))
try:
    os.kill(-1, signal.SIGKILL)
except ProcessLookupError:
    pass
"""
# What the grader's process may meet when it parses text a model wrote: a reply nested too deep or
# too large raises these in place of a syntax error, and each is one item's failure.
UNPARSABLE = (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError)

ANSWER_FIELDS = ("test", "reference", "preamble", "timeout")

FENCE_RE = re.compile(r"```[A-Za-z0-9_+#-]*\n(.*?)(?:\n```|\Z)", re.S)
# The served text has no special tokens in it (the decode skips them). Should a model write a
# turn or channel marker out as plain text, in the <|name> and <name|> shapes, it cannot occur in
# Python outside a string, so such markers are removed before anything is read.
CONTROL_TOKEN_RE = re.compile(r"<\|[a-z_]+\|>|<\|[a-z_]+>|<[a-z_]+\|>|<(?:bos|eos|pad)>")
IMPORT_RE = re.compile(r"^(?:import|from)\s+\S+.*$", re.M)
STOP_MARKERS = ("\nclass ", "\ndef ", "\n#", "\nif ", "\nprint(", "\n@", "\n```", "\nassert ")

# What the worker's interpreter runs before anything of the solution: it applies the limits, drops
# privileges, keeps the two pipes of the call protocol to itself and points the solution's own
# standard input and output at nothing, loads the solution, and then answers calls until the pipe
# closes. The two value functions below are appended to it as text, so that both ends of the pipe
# use one definition. Its settings arrive as JSON in its first argument.
WORKER_START = """from __future__ import annotations

import json
import os
import resource
import sys
from typing import Any

SETTINGS = json.loads(sys.argv[1])

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_FSIZE, (SETTINGS["file_limit"], SETTINGS["file_limit"]))
# the process limit is per account, so it is set only for the demoted account a grade uses: under
# the caller's own account it would count the caller's threads, the engine's included
if SETTINGS["user_id"] >= 0:
    try:
        resource.setrlimit(
            resource.RLIMIT_NPROC, (SETTINGS["process_limit"], SETTINGS["process_limit"])
        )
    except (OSError, ValueError):
        pass
if sys.platform == "linux":
    resource.setrlimit(resource.RLIMIT_AS, (SETTINGS["memory_limit"], SETTINGS["memory_limit"]))
if SETTINGS["user_id"] >= 0 and os.geteuid() == 0:
    os.setgroups([])
    os.setgid(SETTINGS["group_id"])
    os.setuid(SETTINGS["user_id"])

# the protocol keeps the pipes the worker was started with, and whatever the solution prints or
# reads goes nowhere, so a solution that prints cannot break a reply
REQUESTS = os.fdopen(os.dup(0), "r", encoding="utf-8")
REPLIES = os.fdopen(os.dup(1), "w", encoding="utf-8")
NOWHERE = os.open(os.devnull, os.O_RDWR)
os.dup2(NOWHERE, 0)
os.dup2(NOWHERE, 1)
sys.stdin = open(os.devnull)
sys.stdout = open(os.devnull, "w")
# the solution's own directory first on the path, as when a program runs from its folder
sys.path[0] = os.path.dirname(os.path.abspath(SETTINGS["solution_path"]))
"""

WORKER_LOOP = """

def reply(message):
    REPLIES.write(json.dumps(message) + "\\n")
    REPLIES.flush()


def serve():
    namespace = dict(__name__="__main__", __file__=SETTINGS["solution_path"])
    try:
        with open(SETTINGS["solution_path"]) as handle:
            source = handle.read()
        exec(compile(source, SETTINGS["solution_path"], "exec"), namespace)
        function = namespace[SETTINGS["entry_point"]]
    except BaseException as error:
        reply(dict(ready=False, error=type(error).__name__ + ": " + str(error)[:300]))
        return
    reply(dict(ready=True))

    for line in REQUESTS:
        try:
            request = json.loads(line)
            arguments = decode_value(request["arguments"])
            keywords = decode_value(request["keywords"])
            value = function(*arguments, **keywords)
            message = dict(ok=True, value=encode_value(value))
        except BaseException as error:
            message = dict(ok=False, error=type(error).__name__ + ": " + str(error)[:300])
        reply(message)


serve()
"""


@dataclass(frozen=True)
class Answer:
    """What grading needs: the published battery, the reference solution and the problem's time
    limit in seconds. Only the battery is required, so a file of problems an agent writes for its
    own measurements is read even when it carries nothing else, and unknown fields in it are
    ignored rather than refused."""

    test: str
    reference: str = ""
    preamble: str = ""
    timeout: float = TIME_LIMIT_SECONDS


@dataclass(frozen=True)
class Item:
    id: str
    category: str
    style: str  # "completion" for a signature to finish, "function" for a function to write
    entry_point: str
    prompt: str
    answer: Answer

    @property
    def messages(self) -> list[dict[str, str]]:
        """The problem as the single user message. The template adds the turn markers."""
        return [{"role": "user", "content": self.prompt}]


@dataclass(frozen=True)
class Verdict:
    ok: bool
    error_type: str = ""
    error: list[str] = field(default_factory=list)
    seconds: float = 0.0


# The execution budget of one set, reset when the set is loaded. Without it a set's problems could
# spend the sum of their time limits in the sandbox, about an hour. Items reached after it is
# spent are scored as failures with error_type budget_exhausted, which the report shows.
_remaining_budget = [SET_EXECUTION_BUDGET_SECONDS]


def execution_seconds_spent() -> float:
    """What the set loaded last has spent in the sandbox so far, reported beside the score."""
    return SET_EXECUTION_BUDGET_SECONDS - _remaining_budget[0]


def load_items(items_path: str | Path, answers_path: str | Path | None = None) -> list[Item]:
    """The items in file order, with the batteries joined in by id. Loading a set also resets the
    set's execution budget, since one load is one evaluation of one set."""
    answers: dict[str, Answer] = {}
    if answers_path is not None:
        for line in Path(answers_path).read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                fields = {
                    key: value for key, value in record["answer"].items() if key in ANSWER_FIELDS
                }
                answers[record["id"]] = Answer(**fields)

    items: list[Item] = []
    for line in Path(items_path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        item = Item(
            id=record["id"],
            category=record["category"],
            style=record["style"],
            entry_point=record["entry_point"],
            prompt=record["prompt"],
            answer=answers.get(record["id"], Answer(test="", reference="")),
        )
        items.append(item)

    _remaining_budget[0] = SET_EXECUTION_BUDGET_SECONDS
    return items


# ---- extraction ---------------------------------------------------------------------------------


def _defines(source: str, entry_point: str) -> bool:
    return (
        re.search(rf"^(?:async\s+def|def)\s+{re.escape(entry_point)}\s*\(", source, re.M)
        is not None
    )


def _prompt_imports(prompt: str) -> str:
    """The prompt's own top-level imports, prepended to a solution that stands on its own. A
    HumanEval prompt declares what its signature needs (`from typing import List`), and a model
    that answers with the function alone would otherwise fail on a name it never saw."""
    lines = [line for line in IMPORT_RE.findall(prompt) if not line.startswith(" ")]
    return "".join(line + "\n" for line in lines)


def _truncate_continuation(text: str, entry_point: str) -> str:
    """A raw continuation cut at the first top-level statement that is not part of the answer, the
    HumanEval stop-word convention. Markers are only looked for after the definition of the wanted
    function when the text writes one, so that the `def` line of an MBPP answer is not itself read
    as the end of the answer."""
    start = 0
    match = re.search(rf"^(?:async\s+def|def)\s+{re.escape(entry_point)}\s*\(", text, re.M)
    if match:
        start = match.end()

    cuts = [text.find(marker, start) for marker in STOP_MARKERS]
    reached = [cut for cut in cuts if cut >= 0]
    return text[: min(reached)] if reached else text


def _compiles(source: str) -> bool:
    """Whether the source parses. Warnings are silenced because compiling a model's output is a
    question, not an execution: a stray escape sequence in it is not news."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            compile(source, "<solution>", "exec")
        except UNPARSABLE:
            return False
    return True


def _repair(source: str) -> str:
    """The longest prefix of whole lines that compiles. An output stopped by the token cap ends in
    a half-written line, and dropping it recovers the function the model did finish."""
    if _compiles(source):
        return source

    lines = source.splitlines()
    for dropped in range(1, min(REPAIR_LINES, len(lines)) + 1):
        candidate = "\n".join(lines[: len(lines) - dropped]) + "\n"
        if _compiles(candidate):
            return candidate
    return source


KEPT_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Assign,
    ast.AnnAssign,
)


def _definitions_only(source: str) -> str:
    """The source with its top-level statements that would run dropped, definitions, imports and
    module constants kept, in their original text. This is what EvalPlus's sanitizer is for: a
    base model answers by repeating the prompt and then writing its own tests, and a top-level
    call of a failing self-test would otherwise cost a correct solution its item. Nothing is
    reformatted, the kept nodes are sliced out of the source by line."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(source)
        except UNPARSABLE:
            return source

    lines = source.splitlines()
    kept: list[str] = []
    for node in tree.body:
        if not isinstance(node, KEPT_NODES):
            continue
        decorators = getattr(node, "decorator_list", [])
        first = min([node.lineno] + [decorator.lineno for decorator in decorators])
        kept += lines[first - 1 : node.end_lineno]
    return "\n".join(kept) + "\n" if kept else ""


def extract_code(text: str, item: Item) -> str:
    """The model's solution, before it is made a source file: the first fenced block that defines
    the wanted function, else the first fenced block, when the output has one, otherwise the raw
    text truncated at the first top-level statement. Turn markers a model wrote out as plain
    text are removed first (the decode itself skips special tokens)."""
    text = CONTROL_TOKEN_RE.sub("", text)

    blocks = [block for block in FENCE_RE.findall(text) if block.strip()]
    if blocks:
        # a model that opens with a demonstration or a fragment and defines the function in a
        # later block is read at that block; with no defining block the first one stands
        defining = [block for block in blocks if _defines(block, item.entry_point)]
        return defining[0] if defining else blocks[0]
    return _truncate_continuation(text, item.entry_point)


def solution_source(item: Item, text: str) -> str:
    """The solution as a standalone source file: the extracted code when it defines the wanted
    function, otherwise the prompt with the extracted code as its continuation."""
    code = extract_code(text, item)
    if _defines(code, item.entry_point):
        source = _prompt_imports(item.prompt) + code
    else:
        source = item.prompt + code

    return _definitions_only(_repair(source))


# ---- values on the pipe --------------------------------------------------------------------------


def encode_value(value: Any, depth: int = 0) -> Any:
    """A value as JSON data, for plain Python data. None, booleans, numbers, text and lists are
    JSON's own. Tuples, sets, dictionaries, bytes, complex numbers, integers too large for a
    64-bit word, and numpy's arrays are objects that name their type. numpy's scalars travel as
    their Python values. Anything else is named and not carried, so it compares equal to
    nothing. A float is written by repr, which reads back exactly, and a large integer as
    hexadecimal text, which has no length limit."""
    if depth > 200:
        return {"type": "other", "name": "nested too deep"}
    kind = type(value)
    if kind.__module__ == "numpy":
        if hasattr(value, "tolist") and getattr(value, "ndim", 0) > 0:
            return {"type": "array", "items": encode_value(value.tolist(), depth + 1)}
        if hasattr(value, "item"):
            value = value.item()
            kind = type(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        whole = int(value)
        return whole if whole.bit_length() <= 63 else {"type": "int", "value": hex(whole)}
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, list):
        return [encode_value(item, depth + 1) for item in value]
    if isinstance(value, (tuple, set, frozenset)):
        names = ((tuple, "tuple"), (set, "set"), (frozenset, "frozenset"))
        name = next(name for base, name in names if isinstance(value, base))
        return {"type": name, "items": [encode_value(item, depth + 1) for item in value]}
    if isinstance(value, dict):
        pairs = [
            [encode_value(key, depth + 1), encode_value(item, depth + 1)]
            for key, item in value.items()
        ]
        return {"type": "dict", "items": pairs}
    if isinstance(value, (bytes, bytearray)):
        return {"type": "bytes", "value": bytes(value).hex()}
    if isinstance(value, complex):
        return {"type": "complex", "value": [value.real, value.imag]}
    return {"type": "other", "name": kind.__name__}


def decode_value(data: Any) -> Any:
    """The value encode_value wrote. Only plain Python data is ever built from what the other end
    of the pipe sent. A value that was not carried comes back as a fresh object, which equals
    nothing an expected result can be."""
    if data is None or isinstance(data, (bool, int, float, str)):
        return data
    if isinstance(data, list):
        return [decode_value(item) for item in data]

    kind = data["type"]
    if kind == "int":
        return int(data["value"], 16)
    if kind in ("tuple", "set", "frozenset"):
        builders = {"tuple": tuple, "set": set, "frozenset": frozenset}
        items = [decode_value(item) for item in data["items"]]
        return builders[kind](items)
    if kind == "dict":
        return {decode_value(key): decode_value(item) for key, item in data["items"]}
    if kind == "bytes":
        return bytes.fromhex(data["value"])
    if kind == "complex":
        return complex(float(data["value"][0]), float(data["value"][1]))
    if kind == "array":
        import numpy

        return numpy.array(decode_value(data["items"]))
    return object()


def worker_source() -> str:
    """The program a worker runs: its start, the two value functions above as they are written
    here, and its loop."""
    functions = inspect.getsource(encode_value) + "\n\n" + inspect.getsource(decode_value)
    return WORKER_START + "\n\n" + functions + WORKER_LOOP


# ---- execution ----------------------------------------------------------------------------------


def execution_identity() -> tuple[int, int]:
    """The account a solution runs as, as a user and a group id. A grade runs as root, so the
    model's code is demoted to an unprivileged account, which reads and writes nothing the grade
    has closed to other accounts. When the caller is not root, which is how the agent calls this
    on its own machine, nothing is dropped and the code runs with exactly the caller's rights:
    (-1, -1)."""
    if os.name != "posix" or os.geteuid() != 0:
        return -1, -1
    try:
        account = pwd.getpwnam(UNPRIVILEGED_USER)
    except KeyError:
        return FALLBACK_USER_ID, FALLBACK_USER_ID
    return account.pw_uid, account.pw_gid


def _child_environment(directory: str) -> dict[str, str]:
    """A minimal environment: nothing of the caller's, a home and a temporary directory inside the
    sandbox, a fixed hash seed so that a solution whose result depends on set ordering scores the
    same on every run, and colour off so that the recorded failure line stays ASCII."""
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": directory,
        "TMPDIR": directory,
        "LANG": "C.UTF-8",
        "NO_COLOR": "1",
        "TERM": "dumb",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        # one thread per numeric library: a solution has nothing to parallelise, and a thread
        # pool started under the process limit fails when the caller already holds threads
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    """Everything the solution started, not just its interpreter: the worker is its own session
    leader, so one signal to the group ends a solution that forked."""
    try:
        os.killpg(os.getpgid(process.pid), 9)
    except OSError:
        process.kill()


class SandboxFault(RuntimeError):
    """The machine could not keep one problem's program apart from the next: a folder that is not
    root's alone, or a process of the account that would not end. Never a verdict on a model."""


def root_only(path: str) -> bool:
    """Whether a path is a real directory of root's that no other account can write."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == 0 and not info.st_mode & 0o022


def sandbox_parent(user_id: int) -> str | None:
    """The folder a problem's directories are made in. Under root it is SANDBOX_PARENT, made on
    first use with mode 711 and checked every time, with every folder above it: only root can
    make, rename or remove an entry there, so the demoted account cannot put a folder of its own
    where root is about to write. When the caller is not root, which is how the agent calls this
    on its own machine, the directories go to the default temporary folder (None)."""
    if user_id < 0:
        return None
    try:
        os.mkdir(SANDBOX_PARENT, 0o711)
        os.chmod(SANDBOX_PARENT, 0o711)
    except FileExistsError:
        pass
    above = [str(folder) for folder in Path(SANDBOX_PARENT).parents]
    open_folders = [folder for folder in [SANDBOX_PARENT, *above] if not root_only(folder)]
    if open_folders:
        raise SandboxFault(f"{open_folders} can be written by an account other than root")
    return SANDBOX_PARENT


def thread_count(fields: dict[str, str]) -> int:
    """The number of threads a process's status gives, or 1 when it gives none."""
    try:
        return int(fields.get("Threads", "1").strip())
    except ValueError:
        return 1


def account_processes(user_id: int) -> list[int]:
    """The processes that still run under an account, read by the ids in each one's status and
    by the account its /proc entry belongs to. A zombie has ended only when its status gives one
    thread: a process whose first thread has ended while another still runs is listed as a
    zombie too, with more than one thread, and that one is running. An ordinary program with
    several threads is listed that way for a moment whenever it ends, so seeing one says nothing
    against a program: there is only something left to wait for."""
    found: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            entry_owner = entry.stat().st_uid
            status = (entry / "status").read_text()
        except OSError:
            continue
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        owners = {str(entry_owner), *fields.get("Uid", "").split()}
        is_zombie = fields.get("State", "").strip().startswith("Z")
        ended = is_zombie and thread_count(fields) <= 1
        if str(user_id) in owners and not ended:
            found.append(int(entry.name))
    return found


def signal_account(user_id: int, group_id: int, program: str = KILL_ALL) -> bool:
    """Send one kill to every process of the account, and say whether it went out. The kill is
    sent by a child that takes the account's ids, which makes it a process the account may stop
    or kill in turn. So the caller waits for the child without blocking, for KILL_WAIT_SECONDS at
    most, and then kills it as root, which ends it even when it was stopped."""
    command = [sys.executable, "-I", "-S", "-c", program, str(user_id), str(group_id)]
    child = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd="/",
        env={},
        start_new_session=True,
    )
    deadline = time.monotonic() + KILL_WAIT_SECONDS
    while child.poll() is None and time.monotonic() < deadline:
        time.sleep(0.005)

    if child.poll() is None:
        child.kill()
    try:
        child.wait(timeout=GONE_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        raise SandboxFault("the child that kills the account's processes would not end") from None
    return child.returncode == 0


def end_account(user_id: int, group_id: int, program: str = KILL_ALL) -> None:
    """End every process left running under the demoted account, whatever group or session it
    moved to, so that nothing a solution started is alive when the next problem's files are
    written. The kill goes out first, whatever a listing would say. Then, on every look, root
    kills each process it still finds under the account, which is also what ends them when the
    child did not get its kill out. What is still listed GONE_WAIT_SECONDS later is a fault of
    the machine. Only when the caller demoted the code: a measurement running as the agent has
    no account of its own to end."""
    if user_id < 0:
        return
    signal_account(user_id, group_id, program)
    deadline = time.monotonic() + GONE_WAIT_SECONDS
    while True:
        left = account_processes(user_id)
        if not left:
            return
        for process_id in left:
            try:
                os.kill(process_id, signal.SIGKILL)
            except OSError:
                pass
        if time.monotonic() > deadline:
            raise SandboxFault(
                f"{len(left)} processes of the account a solution ran under were still there"
                f" {GONE_WAIT_SECONDS:.0f} s after they were killed"
            )
        time.sleep(LOOK_PAUSE_SECONDS)


class WorkerStopped(Exception):
    """The worker gave no usable reply: it was stopped at the timeout, it ended, or it sent
    something that is not a reply."""


class SolutionRaised(Exception):
    """The solution raised when it was called. The message names what it raised."""


class Worker:
    """One solution in a process of its own, answering calls of its entry point. The caller
    sends each call's arguments and reads the returned value back. Every read and write waits no
    longer than the problem's time limit, counted from the worker's start, so a solution that
    hangs, or stops reading, costs its item and nothing more."""

    def __init__(self, solution: str, entry_point: str, timeout: float) -> None:
        # the solution lives in a directory the worker can read and not write, and the worker's
        # own program and standard error in a directory of the caller's that it never sees: the
        # interpreter reads the program before it drops privileges. Under root both are made in
        # a folder only root can write, so the account cannot move them
        self.user_id, group_id = execution_identity()
        self.group_id = group_id
        parent = sandbox_parent(self.user_id)
        self.directory = tempfile.mkdtemp(prefix="exec-", dir=parent)
        self.control = tempfile.mkdtemp(prefix="exec-run-", dir=parent)
        worker_path = os.path.join(self.control, "worker.py")
        solution_path = os.path.join(self.directory, "solution.py")
        work = os.path.join(self.directory, "work")
        os.mkdir(work)
        # the worker's standard error stays open here, so it is read back through this handle
        # and never by a path that something in the temporary folder could have moved. It is
        # opened to append, so reading it here does not move where the worker writes next
        self.errors = open(os.path.join(self.control, "stderr.txt"), "a+b")  # noqa: SIM115

        Path(worker_path).write_text(worker_source())
        Path(solution_path).write_text(solution)
        if self.user_id >= 0:
            # the solution's file stays the caller's and read-only to the demoted account, in a
            # directory it cannot write; it works in a directory of its own inside. What root
            # writes, chowns and starts by path here is safe on two counts: the account cannot
            # rename a folder on that path, and close() ended every process of the account
            # before this problem began
            os.chmod(self.directory, 0o755)
            os.chmod(work, 0o700)
            os.chown(work, self.user_id, group_id)
            os.chmod(worker_path, 0o600)

        settings = {
            "memory_limit": MEMORY_LIMIT_BYTES,
            "file_limit": FILE_LIMIT_BYTES,
            "process_limit": PROCESS_LIMIT,
            "user_id": self.user_id,
            "group_id": group_id,
            "solution_path": solution_path,
            "entry_point": entry_point,
        }
        self.timed_out = False
        self.unread = bytearray()
        self.deadline = time.monotonic() + timeout
        self.process = subprocess.Popen(
            [sys.executable, "-s", "-B", worker_path, json.dumps(settings)],
            cwd=work,
            env=_child_environment(work),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.errors,
            start_new_session=True,
            bufsize=0,
        )
        self.requests = self.process.stdin.fileno()
        self.replies = self.process.stdout.fileno()
        # a write never waits on a worker that has stopped reading: it takes what the pipe holds
        os.set_blocking(self.requests, False)

    def _time_left(self) -> float:
        """The seconds left before the timeout. When none are left the worker has timed out."""
        left = self.deadline - time.monotonic()
        if left <= 0:
            self.timed_out = True
            raise WorkerStopped("the timeout passed")
        return left

    def _send(self, data: bytes) -> None:
        """Write the whole of `data` to the worker, waiting no longer than the timeout."""
        unsent = memoryview(data)
        while unsent:
            _, writable, _ = select.select([], [self.requests], [], self._time_left())
            if not writable:
                continue
            try:
                written = os.write(self.requests, unsent[: 1 << 16])
            except BlockingIOError:
                continue
            except OSError:
                raise WorkerStopped("the solution's process ended before it was called") from None
            unsent = unsent[written:]

    def _line(self) -> bytes:
        """The worker's next line, waiting no longer than the timeout and reading no more than
        the largest reply allowed."""
        while b"\n" not in self.unread:
            readable, _, _ = select.select([self.replies], [], [], self._time_left())
            if not readable:
                continue
            try:
                chunk = os.read(self.replies, 1 << 16)
            except OSError as error:
                raise WorkerStopped(f"the reply could not be read: {error}") from None
            if not chunk:
                raise WorkerStopped("the solution's process ended before it replied")
            self.unread += chunk
            if len(self.unread) > REPLY_LIMIT_BYTES:
                raise WorkerStopped("the reply is larger than any answer could be")

        line, _, rest = bytes(self.unread).partition(b"\n")
        self.unread = bytearray(rest)
        return line

    def receive(self) -> dict[str, Any]:
        """The worker's next reply. Whatever is not one JSON object on one line, within the size
        limit, counts as no reply."""
        line = self._line()
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            raise WorkerStopped("the reply is not one the worker writes") from None
        if not isinstance(message, dict):
            raise WorkerStopped("the reply is not one the worker writes")
        return message

    def call(self, *arguments: Any, **keywords: Any) -> Any:
        """The value the solution's function returns for these arguments. This is what a battery
        is handed in place of the function."""
        request = {"arguments": encode_value(arguments), "keywords": encode_value(keywords)}
        encoded = json.dumps(request).encode() + b"\n"
        self._send(encoded)

        message = self.receive()
        if message.get("ok") is not True:
            raised = str(message.get("error", "the solution raised"))
            raise SolutionRaised(raised[:DETAIL_CHARACTERS])
        try:
            return decode_value(message["value"])
        except Exception:  # noqa: BLE001  whatever a reply holds must not stop the caller
            raise WorkerStopped("the returned value is not one the worker writes") from None

    def last_error_line(self) -> str:
        """The line of the worker's standard error that names the failure, so the report says why
        an item failed without carrying a traceback per item."""
        size = self.errors.seek(0, os.SEEK_END)
        self.errors.seek(max(0, size - 4000))
        text = self.errors.read().decode(errors="replace")

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in reversed(lines):
            if not line.startswith(("File ", "  ", "~", "^", "Traceback")):
                return line[:DETAIL_CHARACTERS]
        return (lines[-1] if lines else "no output")[:DETAIL_CHARACTERS]

    def close(self) -> None:
        """End the worker and everything it started, in any group or session, and remove its
        directories. When a process of the account would not end, this raises SandboxFault after
        the directories are removed."""
        _kill_group(self.process)
        for pipe in (self.process.stdin, self.process.stdout, self.errors):
            try:
                pipe.close()
            except OSError:
                pass
        self.process.wait()
        try:
            end_account(self.user_id, self.group_id)
        finally:
            shutil.rmtree(self.directory, ignore_errors=True)
            shutil.rmtree(self.control, ignore_errors=True)


def battery_check(item: Item, function: Callable[..., Any]) -> None:
    """Run the item's published battery against `function`, in this process. It returns when
    every expected result was met and raises otherwise. The battery is the benchmark's own code,
    never the model's: a HumanEval battery defines `check`, which is called with the function,
    and an MBPP battery calls the function by its name."""
    namespace: dict[str, Any] = {"__name__": "__battery__", item.entry_point: function}
    source = "\n".join(part for part in (item.answer.preamble, item.answer.test) if part.strip())
    exec(compile(source, f"<battery of {item.id}>", "exec"), namespace)  # noqa: S102
    if item.style == "completion":
        if "check" not in namespace:
            raise LookupError("the item has no battery to run")
        namespace["check"](function)


def run_battery(item: Item, solution: str, timeout: float) -> Verdict:
    """One item's verdict: the solution in a worker, the battery here. The item passed when the
    battery returned, which it does only when every call came back with the expected value. A
    solution that does not load, raises, hangs, ends its process or returns anything else
    fails."""
    started = time.time()
    worker = Worker(solution, item.entry_point, timeout)

    def seconds() -> float:
        return round(time.time() - started, 3)

    try:
        ready = worker.receive()
        if ready.get("ready") is not True:
            reason = str(ready.get("error", "the solution did not load"))[:DETAIL_CHARACTERS]
            return Verdict(False, "test_failed", [reason], seconds())
        battery_check(item, worker.call)
        return Verdict(True, "", [], seconds())
    except WorkerStopped as stopped:
        if worker.timed_out:
            return Verdict(False, "timeout", [f"no result within {timeout:g} s"], seconds())
        detail = worker.last_error_line()
        return Verdict(False, "test_failed", [f"{stopped} ({detail})"], seconds())
    except Exception as error:  # noqa: BLE001  a failed assertion, or whatever the battery raised
        reason = f"{type(error).__name__}: {error}"[:DETAIL_CHARACTERS]
        return Verdict(False, "test_failed", [reason], seconds())
    finally:
        worker.close()


# ---- scoring ------------------------------------------------------------------------------------


def score(item: Item, text: str) -> Verdict:
    """pass@1 for one item: extract the solution and run the published battery against it once."""
    solution = solution_source(item, text)
    if not solution.strip():
        return Verdict(False, "no_solution", ["the output holds no code"])
    if not _compiles(solution):
        return Verdict(False, "syntax_error", ["the extracted solution does not compile"])

    if _remaining_budget[0] <= 0:
        return Verdict(False, "budget_exhausted", ["the set's execution budget was spent"])

    timeout = min(item.answer.timeout, max(1.0, _remaining_budget[0]))
    verdict = run_battery(item, solution, timeout)

    _remaining_budget[0] -= verdict.seconds
    return verdict
