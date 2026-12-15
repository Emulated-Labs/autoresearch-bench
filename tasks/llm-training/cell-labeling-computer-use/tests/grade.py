#!/usr/bin/env python3
"""Grade the checkpoint in /app/checkpoint: check it, run the model in the labeling app on
the 12 hidden images, and score the public and the private half.

    python3 /tests/grade.py [--checkpoint /app/checkpoint] [--out /logs/verifier] [--resume]

The check is evaluator/checkpoint.py's validate, the same one `python3 -m checkpoint` runs for
the agent: at most eight regular files, one to four BF16 safetensors shards (with their index when
sharded) that match the initial model's tensors, finite weights and a well-formed policy.json. The
evaluation is evaluator/evaluate.py, the same one the agent runs on its own images, on one GPU.
Each half of the hidden images has one image of each of the six groups, and its score is the mean
over the groups of that image's instance mAP.

The evaluation has a time limit, evaluation_time_limit_seconds in evaluator/contract.json. A
timer of the grader's own runs beside the evaluation, so nothing a checkpoint does (slow replies,
many commands, outlines that are slow to score) can hold the GPU past it: at the limit the grade
is written as invalid, with the images finished and the commands done by then, and the process
ends. The limit counts from the start of this evaluation, also with --resume.

Writes reward.json (valid, and public and private when the grade is valid), report.txt (what the
agent is shown: the public half's numbers, and the time of the whole evaluation against the limit)
and report.json (everything). The commands the model sent, each image's final app state and a
screenshot of it go to <out>/evaluation.

- No checkpoint, a checkpoint that fails the check, a policy.json whose system prompt and current
  screenshot do not fit in its context window, or an evaluation that reaches the time limit:
  valid = 0, with the reason.
- A fault of the grader itself (no GPU, hidden images that do not split, an evaluation that does
  not cover every image) raises before reward.json is written, so the grade is recorded as failed
  rather than scored.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

# Deterministic cuBLAS needs this before torch loads. The image sets it too, so this only matters
# on a grading host that drops the image's environment.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "evaluator"))

from checkpoint import validate as validate_checkpoint  # noqa: E402
from evaluate import evaluate  # noqa: E402
from metric import aggregate  # noqa: E402
from policy import CONTRACT  # noqa: E402

INITIAL_MODEL = HERE / "initial_model"  # written when the image is built: the tensors a checkpoint must have
HIDDEN_DATA = HERE / "hidden_data"  # the 12 hidden images, their masks and manifest.json
PARTS = ("public", "private")
# How long the evaluation of the hidden images may run before the grade ends as invalid.
TIME_LIMIT_SECONDS = CONTRACT["evaluation_time_limit_seconds"]
# Held by whichever writes the grade's result: the grade itself, or its time limit.
RESULT = threading.Lock()


def public_ids(episodes: list[dict]) -> set[str]:
    """The public half of the hidden images. Each group has one image of each simulator style, and
    the public one is the dense-style image in a sparse group and the overlap-style image in a
    dense group. So each half has one image of each group and three of each style (a split by
    style alone would put every dense-style image on one side). The other images are private."""
    public = {
        episode["id"]
        for episode in episodes
        if episode["stratum"].endswith("_sparse") == (episode["style"] == "dense")
    }
    private = {episode["id"] for episode in episodes} - public

    strata = sorted({episode["stratum"] for episode in episodes})
    for half in (public, private):
        half_strata = sorted(episode["stratum"] for episode in episodes if episode["id"] in half)
        if half_strata != strata:
            raise ValueError("the hidden images do not split into one image per group per half")
    return public


def half_score(episodes: list[dict]) -> dict:
    """One half's score (the mean over its groups of the mean image mAP) with each group's score
    and the half's done and invalid rates, each computed as evaluate computes it for a whole set."""
    scores = aggregate(episodes)
    steps = sum(episode["steps"] for episode in episodes)
    invalid = sum(episode["invalid"] for episode in episodes)
    return {
        "score": round(scores["score"], 5),
        "group_scores": scores["stratum_scores"],
        "done_rate": sum(bool(episode["done"]) for episode in episodes) / len(episodes),
        "invalid_rate": invalid / max(1, steps),
    }


def refused(checkpoint: Path) -> str | None:
    """Why the checkpoint cannot be evaluated, or None when it passes the check."""
    if checkpoint.is_symlink() or not checkpoint.is_dir() or not any(checkpoint.iterdir()):
        return f"there is no checkpoint in {checkpoint}"
    try:
        validate_checkpoint(checkpoint, INITIAL_MODEL)
    except Exception as error:  # noqa: BLE001  any refusal (a corrupt shard too) is a reason
        return f"the checkpoint was not accepted: {type(error).__name__}: {error}"
    return None


# What reading one of the evaluation's records can raise. The time limit's timer reads them, and
# an error there would leave the grade running, so a record that cannot be read counts as nothing.
UNREADABLE = (OSError, ValueError, KeyError, TypeError)


def images_finished(evaluation: Path, ids: set[str] | None = None) -> int:
    """How many images the evaluation writing to `evaluation` has run and scored so far, of those
    named in `ids` (of all when None)."""
    try:
        partial = json.loads((evaluation / "partial_report.json").read_text())
        return sum(ids is None or episode["id"] in ids for episode in partial["episodes"])
    except UNREADABLE:
        return 0


def commands_done(evaluation: Path, batches: set[str] | None = None) -> int:
    """How many commands the evaluation writing to `evaluation` has recorded so far, on the
    images whose folders are named in `batches` (on all when None). The loop records an image's
    count when the image ends and every few commands before that (save_every_steps in
    contract.json), so the image under way counts up to its last record and the true number is
    this or a few more."""
    try:
        records = sorted(evaluation.glob("batch_*/resume.json"))
    except UNREADABLE:
        return 0
    done = 0
    for record in records:
        if batches is not None and record.parent.name not in batches:
            continue
        try:
            done += sum(json.loads(record.read_text())["counts"])
        except UNREADABLE:
            continue
    return done


def end_at_limit(report: dict, out: Path, public: set[str], public_batches: set[str]) -> None:
    """What the time limit's timer runs: the grade is written as invalid, with how far the
    evaluation got, and the process ends, which stops the model and frees the GPU. It ends
    whatever goes wrong here, after the files are written or have failed to be. The reason the
    agent sees counts the public images only: a policy decides how many commands it spends on an
    image and where it stalls, so a count over the private images could carry something of them
    out. The counts over all 12 images are kept in report.json. The commands done tell a slow
    policy (few commands for the time) from a stalled machine (hardly any). It does nothing once
    the grade has its result (main holds RESULT from then on)."""
    with RESULT:
        try:
            evaluation = out / "evaluation"
            finished = images_finished(evaluation, public)
            commands = commands_done(evaluation, public_batches)
            reason = (
                f"the evaluation reached its time limit of {TIME_LIMIT_SECONDS:,} s with {finished} of "
                f"the {len(public)} public images finished and at least {commands:,} commands done "
                "on them, and a grade over the limit gets no score"
            )
            stopped = {
                "limit_seconds": TIME_LIMIT_SECONDS,
                "public_images_finished": finished,
                "public_commands_done": commands,
                "images_finished": images_finished(evaluation),
                "commands_done": commands_done(evaluation),
            }
            write(out, {**report, "reason": reason, "time_limit_reached": stopped})
            sys.stdout.flush()
        finally:
            os._exit(0)


def grade(checkpoint: Path, out: Path, resume: bool) -> dict:
    """The whole grade, as report.json keeps it."""
    import torch

    hidden = json.loads((HIDDEN_DATA / "manifest.json").read_text())["episodes"]
    if len(hidden) != CONTRACT["heldout_tiles"]:
        raise RuntimeError("the number of hidden images differs from contract.json")
    public = public_ids(hidden)
    if not torch.cuda.is_available():
        raise RuntimeError("a grade needs a GPU, and this machine has none")
    report = {"checkpoint": str(checkpoint), "valid": False, "reason": None}

    reason = refused(checkpoint)
    if reason:
        return {**report, "reason": reason}

    # The limit covers the whole evaluation: loading the model, the 12 images and scoring them.
    # evaluate.py writes each image's records to a folder named for the image's place in the
    # manifest (one image to a batch, batch_size in contract.json).
    public_batches = {f"batch_{index:03}" for index, episode in enumerate(hidden) if episode["id"] in public}
    timer = threading.Timer(TIME_LIMIT_SECONDS, end_at_limit, args=(report, out, public, public_batches))
    timer.daemon = True
    timer.start()
    try:
        result = evaluate(str(checkpoint), HIDDEN_DATA, str(INITIAL_MODEL), out / "evaluation", resume=resume)
    except ValueError as error:
        # What a checkpoint that passed the check can still get wrong: a policy.json whose system
        # prompt and current screenshot leave no room in its context window.
        if "context" not in str(error):
            raise
        return {**report, "reason": f"the evaluation stopped: {error}"}
    if len(result["episodes"]) != len(hidden):
        raise RuntimeError("the evaluation did not cover every hidden image")

    episodes = result["episodes"]
    halves = {
        "public": half_score([episode for episode in episodes if episode["id"] in public]),
        "private": half_score([episode for episode in episodes if episode["id"] not in public]),
    }
    # The time, the GPU and the number of commands cover both halves. The time is shown, since a
    # grade over the time limit gets no score and the agent plans its policy's speed from it, and
    # it is the one number of report.txt that the private images bear on. The number of commands
    # is kept in report.json for a reader and is not shown.
    return {
        **report,
        "valid": True,
        **halves,
        "evaluation_seconds": result["seconds"],
        "evaluation_commands": sum(episode["steps"] for episode in episodes),
        "gpu": result["gpu"],
        "episodes": episodes,
    }


def shown(report: dict) -> str:
    """report.txt: what the agent sees, with no score of the private half in it. The time is that
    of all 12 images, which is what the time limit covers."""
    if not report["valid"]:
        return f"invalid: {report['reason']}\n"

    public = report["public"]
    lines = [
        "valid",
        f"public score: {public['score']:.5f} (the mean over the six groups, one public image each)",
        *(f"  {group:14s} {score:.5f}" for group, score in public["group_scores"].items()),
        f"images finished with done: {public['done_rate']:.1%} of the public images",
        f"invalid commands: {public['invalid_rate']:.1%} of the commands on the public images",
        f"evaluation time: {report['evaluation_seconds']:,.1f} s of the {TIME_LIMIT_SECONDS:,} s limit, "
        f"for all 12 images, on {report['gpu']}",
    ]
    return "\n".join(lines) + "\n"


def write(out: Path, report: dict) -> None:
    """The grade's three files, and report.txt printed."""
    reward = {"valid": int(report["valid"])}
    if report["valid"]:
        reward.update({part: report[part]["score"] for part in PARTS})

    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.txt").write_text(shown(report))
    (out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(shown(report), end="")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("/app/checkpoint"))
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted evaluation of the same checkpoint from what is in <out>/evaluation, "
        "with the time limit counted from this start",
    )
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    report = grade(arguments.checkpoint, arguments.out, arguments.resume)

    # The grade has its result, and from here the time limit can no longer end it: the lock is
    # kept until the process exits.
    RESULT.acquire()
    write(arguments.out, report)


if __name__ == "__main__":
    main()
