#!/usr/bin/env python3
"""Grade a submitted checkpoint: check it, serve it, ask it the hidden questions, run it through
the retention benchmarks, and score it on the public and on the private half of the answerable
questions.

    python3 /tests/grade.py [--model /app/model] [--out /logs/verifier]

Writes reward.json (valid, and public and private when valid), report.txt (what the agent is
shown: the public half's numbers, the decline score and the retention benchmarks, never a private
number), report.json (everything) and replies.jsonl.gz (every reply with its verdict).

The score is the answer score as it is measured: the share of the answerable questions answered,
averaged over their kinds, on the public half of those questions for the public score and on the
private half for the private score. Nothing else enters it.

A grade is invalid, with valid = 0 and the reason, when the checkpoint fails a check, when the
server cannot load it, when the model does not meet the threshold of a retention benchmark, or
when it declines too few of the questions the material does not cover (evaluator/thresholds.py).
The decline score is measured on the whole set of questions to decline. The retention benchmarks
are measured on the items in hidden_retention/, which are in this folder alone: the agent holds
other items of the same benchmarks.

A server that does not come up (a start that has not come up after SERVER_START_SECONDS in
evaluator/measure.py counts as one that did not) has one of two causes, and the grade tells them
apart on the machine it runs on (`unservable`). It starts the server again, each time in a process
of its own: first on the base model, then on the checkpoint. The checkpoint is the cause when the
base model is served and the checkpoint, at this second try, is not: the grade is invalid, with what
the server said. In every other case (the base model is not served either, it is not on this
machine, or the checkpoint is served at the second try) the machine is the cause. That, like
anything else that goes wrong after the checks pass (no GPU, a failure while measuring), raises
before reward.json is written, so the grade is recorded as failed and the same submission can be
sent again.

The HumanEval benchmark executes programs the submitted model wrote, under an unprivileged account
(evaluator/scorers/humaneval.py). Nothing of the grader may be readable or writable by that
account, and neither may the submitted folder: this folder holds the hidden questions and the
hidden items with their answers, the results folder holds the reward, and a file in the submitted
folder would let a program the model writes load answers that were sent along with it. So this
folder is closed to other accounts before anything is measured, the submitted folder is given to
root and closed with everything in it, and the temporary folder gets its sticky bit, so that no
account can rename what another made there. The grade stops, as a fault of the grading machine,
if it does not run as root or if that account can get into any of the three folders.

The answerable questions are split into a public and a private half by a fixed rule (`halves`):
they are sorted by kind and facets, and within those by a seeded hash of the set's name and the
question's id, then dealt to the two halves in turn. Both halves so have the same make-up.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evaluator import base_model  # noqa: E402
from evaluator.checkpoint import check_checkpoint, failed  # noqa: E402
from evaluator.measure import (  # noqa: E402
    SERVER_START_SECONDS,
    ModelNotServed,
    measure,
    question_set_summary,
    retention_summary,
    write_replies,
)
from evaluator.scorers.humaneval import execution_identity  # noqa: E402
from evaluator.thresholds import (  # noqa: E402
    DECLINE_THRESHOLD,
    decline_unmet,
    declines_enough,
    requirement,
    unmet,
)

HIDDEN_QUESTIONS = HERE / "hidden_questions"
HIDDEN_RETENTION = HERE / "hidden_retention"
# What the grading image must hold. A grade on anything else would be a score on something else.
EXPECTED_QUESTIONS = {"answerable": 2725, "unanswerable": 596}
EXPECTED_RETENTION_ITEMS = {
    "gsm8k": 300,
    "mmlu_pro": 300,
    "ifeval": 241,
    "humaneval": 82,
    "arc_challenge": 300,
    "c4_bits_per_byte": 200,
}
HALVES = ("public", "private")
SPLIT_SEED = 0
SCORE_DIGITS = 5
CHILD_STOP_SECONDS = 60  # how long a process the server left may take to end once told to
ERROR_SHOWN = 300  # characters of the server's own error that a reason quotes
# An error as a program prints it when it ends on one: the error's name, a colon, what it says.
NAMED_ERROR = re.compile(r"[A-Za-z_][\w.]*(?:Error|Exception): .*")
# The line the server ends on whatever went wrong, which says nothing about the cause.
GENERIC_ERROR = "Engine core initialization failed"

# What the unprivileged account tries in each folder a grade keeps to itself: to list it, to
# reach into it, and to make a file in it. It exits 0 only when every attempt was refused.
OUTSIDER_PROBE = """
import os
import sys

got_in = []
for folder in sys.argv[1:]:
    try:
        os.listdir(folder)
        got_in.append("listed " + folder)
    except OSError:
        pass
    try:
        os.stat(os.path.join(folder, "."))
        got_in.append("reached into " + folder)
    except OSError:
        pass
    try:
        with open(os.path.join(folder, "outsider"), "w"):
            pass
        got_in.append("wrote in " + folder)
    except OSError:
        pass
print(", ".join(got_in))
sys.exit(1 if got_in else 0)
"""


def check(model_dir: Path) -> tuple[list[str], list[str]]:
    """Every check as a line of the report, and the reasons the checkpoint cannot be scored. A
    checkpoint transformers cannot read is the checkpoint's fault, so it is a reason, not a
    crash."""
    try:
        findings = check_checkpoint(model_dir)
    except Exception as error:  # noqa: BLE001
        reason = f"the checkpoint could not be read: {type(error).__name__}: {error}"[:1000]
        return [f"[FAILED] {reason}"], [reason]
    lines = [
        f"[{'ok' if finding.ok else 'FAILED'}] {finding.check}"
        + (f" ({finding.detail})" if finding.detail else "")
        for finding in findings
    ]
    reasons = [
        f"{finding.check}: {finding.detail}" if finding.detail else f"{finding.check}: failed"
        for finding in failed(findings)
    ]
    return lines, reasons


def require_gpu() -> None:
    """The model is served with vLLM on a CUDA GPU, so a grade without one would say nothing about
    the checkpoint. NVML answers without starting CUDA in this process."""
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("this machine cannot grade: no CUDA GPU is visible")


def named_error(printed: str) -> str:
    """The error a program names in what it printed: the last line of the form "SomeError: what
    it says" that is not the server's general last line, with the line after it when the error
    only counts what follows. Empty when it names none."""
    lines = [line.strip() for line in printed.splitlines() if line.strip()]
    found = [(position, NAMED_ERROR.search(line)) for position, line in enumerate(lines)]
    named = [(position, match.group(0)) for position, match in found if match]
    specific = [entry for entry in named if GENERIC_ERROR not in entry[1]]
    if not (specific or named):
        return lines[-1][:ERROR_SHOWN] if lines else ""

    position, error = (specific or named)[-1]
    counts_what_follows = " validation error" in error and position + 1 < len(lines)
    following = f" {lines[position + 1]}" if counts_what_follows else ""
    return (error + following)[:ERROR_SHOWN]


def comes_up(model_dir: Path) -> tuple[bool, str]:
    """Whether the server comes up on a model and replies, tried in a process of its own so that
    a start that fails leaves nothing behind in this one. With it, the error that process
    named."""
    command = [sys.executable, "-m", "evaluator.model", str(model_dir)]
    try:
        probe = subprocess.run(
            command,
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=SERVER_START_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"no reply after {SERVER_START_SECONDS} seconds"

    return probe.returncode == 0, named_error(probe.stdout + probe.stderr)


def stop_children() -> None:
    """End the processes the server's start left in this one (its engine), and wait for them to
    be gone, so that the GPU memory they hold is free before the server is started again."""
    children = multiprocessing.active_children()
    for child in children:
        child.terminate()
    for child in children:
        child.join(CHILD_STOP_SECONDS)
        if child.is_alive():
            child.kill()
            child.join(CHILD_STOP_SECONDS)


def unservable(model_dir: Path, error: ModelNotServed) -> str:
    """The reason a grade is invalid when the server did not come up and the checkpoint is the
    cause: on this machine, now, the base model is served and the checkpoint a second time is
    not. When the machine is the cause this raises, and the grade is recorded as failed."""
    stop_children()

    base = Path(base_model.WEIGHTS_DIR)
    if not (base / "config.json").is_file():
        raise RuntimeError(
            f"this machine cannot grade: the server did not come up ({error}) and the base model"
            f" is not at {base}, so the cause cannot be told"
        ) from error
    base_served, base_error = comes_up(base)
    if not base_served:
        raise RuntimeError(
            "this machine cannot grade: the server comes up on neither the checkpoint nor the"
            f" base model ({base_error})"
        ) from error
    served_now, checkpoint_error = comes_up(model_dir)
    if served_now:
        raise RuntimeError(
            "this machine could not grade: the server came up on the checkpoint at the second"
            f" try, after {error}"
        ) from error
    return (
        "the checkpoint passes the checks and the server cannot load it: on the grading machine"
        " the server comes up on the base model and, tried twice, not on the checkpoint"
        f" ({checkpoint_error})"
    )


def require_root() -> None:
    """Stop the grade unless it runs as root. A grade under any other account cannot demote the
    programs the model writes, which would then run with the grader's own rights."""
    user_id, _ = execution_identity()
    if user_id < 0:
        raise RuntimeError(
            "this machine cannot grade: the grade does not run as root, so the programs the"
            " model writes cannot be run under another account"
        )


def close_to_other_accounts(folder: Path) -> None:
    """Take the group's and every other account's rights off a folder of the grader's own, so
    that nothing in it can be listed, read or written by them."""
    mode = stat.S_IMODE(folder.stat().st_mode)
    os.chmod(folder, mode & stat.S_IRWXU)


def take_and_close(folder: Path) -> None:
    """Give the submitted folder and everything in it to root, with no rights left to the group
    or to other accounts. The folder arrives with the account and modes of the archive it was
    sent in, which another account could read. The checks and the server read it as root. A
    link is given to root and not followed: the checks refuse a folder that holds one."""
    if folder.is_symlink() or not folder.is_dir():
        return
    entries = [folder]
    for parent, directories, files in os.walk(folder, followlinks=False):
        entries += [Path(parent) / name for name in (*directories, *files)]
    for entry in entries:
        os.chown(entry, 0, 0, follow_symlinks=False)
        if not entry.is_symlink():
            os.chmod(entry, stat.S_IMODE(entry.stat().st_mode) & stat.S_IRWXU)
    os.chmod(folder, stat.S_IRWXU)


def keep_temporary_folder_sticky() -> None:
    """Set the temporary folder to mode 1777, as it is on an ordinary machine. A grading container
    can come up with the sticky bit missing, and then any account can rename a folder another
    account made there."""
    temporary = Path("/tmp")
    if temporary.is_dir() and not temporary.is_symlink():
        os.chmod(temporary, 0o1777)


def require_closed(folders: list[Path]) -> None:
    """Stop the grade unless the account that HumanEval programs run under is refused in every
    one of the folders."""
    user_id, group_id = execution_identity()

    probe = subprocess.run(
        [sys.executable, "-I", "-c", OUTSIDER_PROBE, *(str(folder) for folder in folders)],
        user=user_id,
        group=group_id,
        extra_groups=[],
        cwd="/",
        env={},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if probe.returncode != 0:
        found = (probe.stdout + probe.stderr).strip()[-500:]
        raise RuntimeError(f"this machine cannot grade: an account other than root {found}")


def halves(set_name: str, records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """A question set's records dealt to the public and the private half. Every combination of
    kind and facets is split in half (one more on one side when its count is odd), and the two
    halves are the same size within one."""

    def order(record: dict[str, Any]) -> tuple[Any, str]:
        stratum = (record["tag"], tuple(sorted(record["facets"].items())))
        key = f"{SPLIT_SEED}:{set_name}:{record['id']}"
        return stratum, hashlib.sha256(key.encode()).hexdigest()

    dealt: dict[str, list[dict[str, Any]]] = {half: [] for half in HALVES}
    for position, record in enumerate(sorted(records, key=order)):
        dealt[HALVES[position % 2]].append(record)
    return dealt


def score_halves(measurement: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The score on each half, with what it is made of: the answer score of that half's
    answerable questions, which is the score, with each kind's share and each facet's."""
    answerable = halves("answerable", measurement["questions"]["answerable"])

    scored: dict[str, dict[str, Any]] = {}
    for half in HALVES:
        answers = question_set_summary(answerable[half])
        scored[half] = {"score": answers["score"], "answerable": answers}
    return scored


def require_whole_sets(measurement: dict[str, Any]) -> None:
    """Every hidden question and every hidden retention item was measured, or the image is not
    the one a grade is defined on."""
    questions = {name: len(records) for name, records in measurement["questions"].items()}
    if questions != EXPECTED_QUESTIONS:
        raise RuntimeError(f"the hidden questions are {questions}, not {EXPECTED_QUESTIONS}")
    items = {name: result["items"] for name, result in measurement["retention"].items()}
    if items != EXPECTED_RETENTION_ITEMS:
        raise RuntimeError(f"the retention items are {items}, not {EXPECTED_RETENTION_ITEMS}")


def question_lines(entry: dict[str, Any]) -> list[str]:
    """A question set's shares by kind and by facet, and how its wrong replies failed."""
    lines = [f"  {kind:<14} {share:.4f}" for kind, share in entry["by_kind"].items()]
    for facet, shares in entry["by_facet"].items():
        listed = ", ".join(f"{value} {share:.4f}" for value, share in shares.items())
        lines.append(f"  by {facet}: {listed}")
    if entry["errors"]:
        listed = ", ".join(f"{error} {count}" for error, count in entry["errors"].items())
        lines.append(f"  wrong replies: {listed}")
    return lines


def shown(report: dict[str, Any]) -> str:
    """report.txt: what the agent sees, with no number of the private half in it."""
    checks = ["checks:", *(f"  {line}" for line in report["checks"])]
    if report.get("unservable"):
        lines = ["invalid: the server cannot load the checkpoint", f"  {report['unservable']}", ""]
        return "\n".join([*lines, *checks]) + "\n"
    if "halves" not in report:
        return "\n".join(["invalid: the checkpoint fails a check", *checks]) + "\n"

    public = report["halves"]["public"]
    answers = public["answerable"]
    about = (
        "the share answered, averaged over the six kinds, on the public half's"
        f" {answers['questions']:,} answerable questions"
    )
    if report["valid"]:
        lines = ["valid", f"public score: {public['score']:.{SCORE_DIGITS}f} ({about})"]
    else:
        lines = [
            "invalid: the model does not meet a threshold",
            *(f"  {reason}" for reason in report["reasons"]),
            "",
            f"answer score: {public['score']:.{SCORE_DIGITS}f} ({about})."
            " It does not count, because the grade is invalid.",
        ]
    lines += [*question_lines(answers), ""]

    declines = report["declines"]
    verdict = "met" if declines["meets_threshold"] else "NOT MET"
    lines.append(
        f"decline score: {declines['score']:.4f} (the share declined plainly, averaged over the"
        f" three kinds, on all {declines['questions']:,} questions to decline)"
        f"   needs at least {DECLINE_THRESHOLD:.2f}   {verdict}"
    )
    lines += [*question_lines(declines), ""]

    lines.append("retention benchmarks, on the grader's own items (a valid grade meets all six):")
    for name, entry in report["retention"].items():
        verdict = "met" if entry["meets_threshold"] else "NOT MET"
        lines.append(
            f"  {name:<18} {entry['score']:.4f} on {entry['items']} items"
            f"   needs {requirement(name)}   {verdict}"
        )
    lines += ["", *checks]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/app/model"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    arguments = parser.parse_args()
    require_root()
    arguments.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    keep_temporary_folder_sticky()
    close_to_other_accounts(HERE)
    take_and_close(arguments.model)
    require_closed([HERE, arguments.out, arguments.model])

    started = time.time()
    check_lines, reasons = check(arguments.model)
    report: dict[str, Any] = {"model": str(arguments.model), "checks": check_lines}
    scores: dict[str, float] = {}

    measurement: dict[str, Any] | None = None
    if not reasons:
        require_gpu()
        try:
            measurement = measure(arguments.model, HIDDEN_QUESTIONS, HIDDEN_RETENTION)
        except ModelNotServed as error:
            report["unservable"] = unservable(arguments.model, error)
            reasons = [report["unservable"]]

    if measurement is not None:
        require_whole_sets(measurement)
        write_replies(arguments.out / "replies.jsonl.gz", measurement)

        scored = score_halves(measurement)
        declines = question_set_summary(measurement["questions"]["unanswerable"])
        declines["threshold"] = DECLINE_THRESHOLD
        declines["meets_threshold"] = declines_enough(declines["score"])
        retention = retention_summary(measurement["retention"])
        for name, result in measurement["retention"].items():
            retention[name]["seconds"] = result["seconds"]
        retention_scores = {name: entry["score"] for name, entry in retention.items()}
        reasons = decline_unmet(declines["score"]) + unmet(retention_scores)

        report["halves"] = scored
        report["declines"] = declines
        report["retention"] = retention
        report["serving"] = measurement["serving"]
        if not reasons:
            scores = {half: round(scored[half]["score"], SCORE_DIGITS) for half in HALVES}
    report["valid"] = not reasons
    report["reasons"] = reasons
    report["grade_seconds"] = round(time.time() - started, 1)
    reward = {"valid": int(not reasons)} | scores

    (arguments.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    # A reason can echo a value of the checkpoint (a tensor name, a model_type) holding a lone
    # surrogate that UTF-8 cannot encode; it is escaped so the grade still writes reward.json.
    (arguments.out / "report.txt").write_text(shown(report), errors="backslashreplace")
    (arguments.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")

    # the results are written: exit without the interpreter teardown that can abort after vLLM
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
