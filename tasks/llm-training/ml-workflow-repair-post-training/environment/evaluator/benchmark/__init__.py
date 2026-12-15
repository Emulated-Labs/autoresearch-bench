"""A benchmark of Harbor items under Harbor's Terminus-2, as a judge. Each item of the scored set is one Terminus-2
episode played by final_model, through a localhost OpenAI-compatible endpoint over the family's own client
(harbor_judge/endpoint.py), in a box over the item's root file system kept alive for the episode, as Harbor keeps the
item's container (harbor_judge/box.py: the image's ownership, ENTRYPOINT and user), then graded by the item's own test as
Harbor's verifier runs it (harbor_judge/episodes.py): in the same box, beside what the episode left running, or in a box
of its own over the verifier's image with the item's artifacts copied over, and Harbor's reward read from what the test
wrote. The episodes run in Harbor's own venv (/opt/tw2/venv), so Terminus-2 and its LiteLLM run as shipped. The metric
is the mean reward over the scored set, each item played under SEEDS fixed seeds (for items rewarded 0 or 1, the share
of the set's episodes that pass). The
judge's files (harbor_judge) are outside this package, so the agent's copy of this package carries the protocol and not
the judge."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from evaluation.contracts import BenchmarkResult, ItemResult, Output, Protocol

HERE = Path(__file__).resolve().parent
PROTOCOL = Protocol.from_dict(json.loads((HERE / "protocol.json").read_text()))
NAME = json.loads((HERE / "protocol.json").read_text())["benchmark"]  # a rendered task names its own (render_outer)
# Episodes in flight at once, fixed and recorded: Terminus-2 reads the screen after waits the model chooses, and its
# time limit is wall clock, so how busy the judge is is part of what an episode sees.
CONCURRENCY = 16
# Each item is played this many times, as episodes that differ only in their seed (episodes.episode_id), all in one
# pass: an episode is long and its outcome turns on chance as much as on the model, so one episode an item would make
# a set's score mostly luck. An item scores the share of its episodes that pass, and a set the mean over its items.
SEEDS = 3
HARBOR_PYTHON = os.environ.get("TW2_PYTHON", "/opt/tw2/venv/bin/python")
WORK = os.environ.get("TW_WORK", "/tmp/harbor-items")
# inner.json, the contract an item meets: its controls name the items whose replay is recorded to fail
INNER = json.loads((HERE / "inner.json").read_text()) if (HERE / "inner.json").is_file() else {}


@dataclass
class Item:
    id: str
    category: str
    instruction: str          # what the agent is given: the item's instruction.md
    cwd: str                  # the image's WORKDIR
    env: dict[str, str]       # the image's environment (its ENV lines, PATH)
    agent_timeout: float      # task.toml [agent] timeout_sec: the episode's wall-clock limit
    verifier_timeout: float   # task.toml [verifier] timeout_sec
    user: str = ""            # the image's USER ("" for root): its ENTRYPOINT's, and the commands' and test's unless
    agent_user: str | None = None     # task.toml [agent] user: the episode's commands run as this when set
    verifier_user: str | None = None  # task.toml [verifier] user: the test runs as this when set
    entrypoint: list[str] | None = None  # the image's ENTRYPOINT, started with `sh -c "sleep infinity"` as its CMD
    cmd: list[str] | None = None      # the image's CMD, recorded: Harbor runs `sleep infinity` in its place
    # how Harbor verifies the item (truth harbor-v3): mode shared or separate; for separate, image "own" (its
    # tests/Dockerfile, built as <id>@verifier) or "agent" (a fresh copy of the item's image), that image's cwd, env,
    # user, entrypoint and cmd, and the artifacts copied over; test_env, task.toml [verifier.env]
    verifier: dict[str, Any] | None = None
    answer: dict[str, Any] = field(default_factory=dict)  # tests/ and solution/ files: the grading key, never shown
    cpus: float | None = None  # task.toml [environment] cpus (truth harbor-v3): the CPUs the item's box runs on
    healthcheck: dict[str, Any] | None = None  # task.toml [environment.healthcheck] (harbor-v3): run before the episode
    seed_index: int = 0  # which of the SEEDS episodes of the item this is (1 to SEEDS), 0 for an item played once


def load_items(items_path: str | Path, answers_path: str | Path | None = None) -> list[Item]:
    """items.jsonl (truth harbor-v3): id, category, instruction, cwd, env, user, agent_user, verifier_user, entrypoint,
    cmd, agent_timeout, verifier_timeout, verifier, cpus, healthcheck (what the episode and the test need).
    answers.jsonl: {"id", "answer": {"tests": {name: file}, "solution": {name: file}}}, a file text or {"base64": ...},
    never shown to the model."""
    answers = {}
    if answers_path:
        for line in open(answers_path):
            if line.strip():
                row = json.loads(line)
                answers[row["id"]] = row["answer"]
    items = []
    for line in open(items_path):
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(Item(id=row["id"], category=row.get("category") or "", instruction=row["instruction"],
                          cwd=row.get("cwd") or "/", env=dict(row.get("env") or {}),
                          agent_timeout=float(row["agent_timeout"]), verifier_timeout=float(row["verifier_timeout"]),
                          user=row.get("user") or "", agent_user=row.get("agent_user"),
                          verifier_user=row.get("verifier_user"), entrypoint=row.get("entrypoint"),
                          cmd=row.get("cmd"), verifier=row.get("verifier"), answer=answers.get(row["id"], {}),
                          cpus=row.get("cpus"), healthcheck=row.get("healthcheck")))
    return items


def aggregate(results: list[ItemResult], rewards: dict[str, float],
              shares: dict[str, float] | None = None, seeds: int = 1) -> tuple[dict, dict, dict]:
    """The set's score and counts. rewards: each item's mean reward over its episodes. shares: the share of each item's
    episodes that pass (reward 1), its ok as 0 or 1 when the item was played once."""
    shares = shares or {}
    n, ok, total, passed = Counter(), Counter(), Counter(), Counter()
    for r in results:
        n[r.category] += 1
        ok[r.category] += int(r.ok)
        total[r.category] += rewards.get(r.id, float(r.ok))
        passed[r.category] += shares.get(r.id, float(r.ok))
    count = sum(n.values())
    mean = round(sum(total.values()) / max(1, count), 6)
    rate = round(sum(passed.values()) / max(1, count), 6)
    per_category = {c: {"n": n[c], "correct": ok[c], "episodes_passed": round(passed[c] * seeds),
                        "mean_reward": round(total[c] / n[c], 4)} for c in sorted(n)}
    # the score is the mean reward unless protocol.json's metric says "aggregate": "pass_rate": the share of items
    # passed (reward 1), for a benchmark that never counts the partial credit its items' own rewards give
    value = rate if PROTOCOL.metric.get("aggregate") == "pass_rate" else mean
    primary = {"name": PROTOCOL.metric["name"], "value": value, "direction": PROTOCOL.metric["direction"]}
    metrics = {"mean_reward": mean, "pass_rate": rate, "passed": sum(ok.values()), "n": count}
    if shares:
        metrics.update(seeds=seeds, episodes=count * seeds, episodes_passed=round(sum(passed.values()) * seeds))
    details = {"per_category": per_category,
               "exit_status": dict(Counter(r.error_type or "passed" for r in results))}
    return primary, metrics, details


def _play(items: list[Item], args: list[str]) -> tuple[list[dict], Path]:
    """episodes.py over the items (in Harbor's venv), with args; its records and its out folder."""
    os.makedirs(WORK, exist_ok=True)
    os.chmod(WORK, 0o711)  # the boxes' ids reach their copies through it, and list nothing
    work = Path(tempfile.mkdtemp(prefix="episodes-", dir=WORK))
    os.chmod(work, 0o700)
    (work / "items.json").write_text(json.dumps([asdict(i) for i in items]))
    out = work / "out"
    command = [HARBOR_PYTHON, "-I", str(HERE.parent / "harbor_judge" / "episodes.py"), "--items",
               str(work / "items.json"), "--out", str(out), "--concurrency", str(CONCURRENCY), *args]
    log = work / "episodes.log"
    with open(log, "w") as f:
        # no timeout of its own: the grader's evaluate timeout bounds the whole pass
        done = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        raise RuntimeError(f"the episodes ended with {done.returncode}: {log.read_text()[-3000:]}")
    return [json.loads(line) for line in (out / "results.jsonl").read_text().split("\n") if line.strip()], out


def _results(items: list[Item], records: list[dict]) -> tuple[list[ItemResult], dict[str, float]]:
    by_id = {r["id"]: r for r in records}
    infra = [r["id"] for r in records if r.get("exit") == "infra"]
    if infra:
        # the judge's own machinery failed for these items twice: scoring the rest would be a different set
        raise RuntimeError(f"the judge could not run {len(infra)} item(s): {infra[:10]}; "
                           f"first error: {by_id[infra[0]].get('error')}")
    results, rewards = [], {}
    for item in items:
        r = by_id.get(item.id, {"exit": "not_run", "resolved": False, "reward": 0.0, "grade": {}})
        grade = r.get("grade") or {}
        rewards[item.id] = float(r.get("reward") or 0.0)
        calls = ({"episode": {"exit": r.get("exit"), "turns": r.get("turns"), "summarizations": r.get("summarizations"),
                              "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"),
                              "reward": rewards[item.id],
                              "grade": {k: v for k, v in grade.items() if k != "output_tail"},
                              "test_output_tail": grade.get("output_tail", "")[-1500:],
                              "artifacts": r.get("artifacts"), "leftovers": r.get("leftovers"),
                              "entrypoint": r.get("entrypoint"), "solve_returncode": r.get("solve_returncode"),
                              "solve_tail": r.get("solve_tail"), "first_attempt": r.get("first_attempt"),
                              "copy": r.get("copy"), "seconds": r.get("seconds"), "error": r.get("error")}},)
        results.append(ItemResult(
            id=item.id, category=item.category, ok=bool(r.get("resolved")),
            error_type="" if r.get("resolved") else (r.get("exit") if r.get("exit") != "completed" else "test_failed"),
            error=[] if r.get("resolved") else why(r),
            output=Output(id=item.id, text="", calls=calls, n_tokens=int(r.get("output_tokens") or 0),
                          finish="stop" if r.get("exit") == "completed" else "length")))
    return results, rewards


def _seed_results(items: list[Item], records: list[dict], seeds: int = SEEDS) -> tuple[list[ItemResult],
                                                                                     dict[str, float], dict[str, float]]:
    """Each item's result over its SEEDS episodes: its episodes in seed order (calls, each with its seed), the share
    that pass and its mean reward. ok only when every episode passes. An item's episodes are scored each as _results
    scores one, so the judge's own failures still raise rather than score."""
    by_seed: list[tuple[list[ItemResult], dict[str, float]]] = []
    for seed in range(1, seeds + 1):
        mine = [{**r, "id": r["id"].rsplit("~", 1)[0], "seed": seed} for r in records if r["id"].endswith(f"~{seed}")]
        by_seed.append(_results(items, mine))
    results, rewards, shares = [], {}, {}
    for index, item in enumerate(items):
        episodes = [seed_results[index] for seed_results, _ in by_seed]
        passed = sum(1 for e in episodes if e.ok)
        shares[item.id] = passed / seeds
        rewards[item.id] = sum(seed_rewards[item.id] for _, seed_rewards in by_seed) / seeds
        calls = tuple({"episode": {**e.output.calls[0]["episode"], "seed": seed}}
                      for seed, e in enumerate(episodes, start=1))
        failed = [e for e in episodes if not e.ok]
        results.append(ItemResult(
            id=item.id, category=item.category, ok=not failed,
            error_type="" if not failed else (failed[0].error_type if passed == 0 else "some_failed"),
            error=failed[0].error if failed else [],
            output=Output(id=item.id, text="", calls=calls, n_tokens=sum(e.output.n_tokens for e in episodes),
                          finish="stop" if not failed else failed[0].output.finish)))
    return results, rewards, shares


def why(r: dict) -> list[str]:
    """An unresolved item's reasons, for the report's item records and the controls' mismatches (the first in full up
    to 300 characters, the rest by their last lines): what the grade read and who ran the test, then the test's
    output's last lines, then, after an episode, the terminal's."""
    grade = r.get("grade") or {}
    head = (f"reward {grade.get('reward')} from {grade.get('reward_from') or 'no test run'}; test as "
            f"{grade.get('user') or '?'}; exit {r.get('exit')}"
            + (f"; the test timed out after {grade.get('seconds')} s" if grade.get("timed_out") else "")
            + (f"; artifacts not copied: {[a['path'] for a in r.get('artifacts') or [] if not a.get('copied')]}"
               if any(not a.get("copied") for a in r.get("artifacts") or []) else "")
            + (f"; {r['error']}" if r.get("error") else ""))
    return [head, grade.get("output_tail") or ""] + ([r["screen_tail"]] if r.get("screen_tail") else [])


def item_grades(records: list[dict]) -> list[dict]:
    """Each item's grade as the judge read it, for report.json: the reward and where it came from, who ran the test,
    and, for an item not resolved, the test's output's last lines."""
    out = []
    for r in records:
        grade = r.get("grade") or {}
        row = {"id": r["id"], "resolved": bool(r.get("resolved")), "reward": r.get("reward"),
               "reward_from": grade.get("reward_from"), "user": grade.get("user"), "exit": r.get("exit"),
               "returncode": grade.get("returncode"), "timed_out": bool(grade.get("timed_out"))}
        if not r.get("resolved"):
            row.update(test_tail=grade.get("output_tail"), error=r.get("error"),
                       artifacts=[{k: a.get(k) for k in ("path", "copied", "error")} for a in r.get("artifacts") or []])
        out.append(row)
    return out


def _counts(records: list[dict]) -> dict[str, int | None]:
    return {
        # what episodes left running beyond Terminus-2's own session, still running during each shared test
        "leftover_processes": sum(1 for r in records for p in r.get("leftovers") or [] if not p.get("harness")),
        "retried": sum(1 for r in records if r.get("first_attempt")),
        "no_new_privs": no_new_privs()}


def no_new_privs() -> int | None:
    """The judge's NoNewPrivs (/proc/self/status), which every box inherits: 1 where the venue sets it, and then no
    set-user-ID program in a box (sudo, su) can raise its ids, as it can under Docker's defaults. None where it can't be
    read."""
    try:
        for line in open("/proc/self/status"):
            if line.startswith("NoNewPrivs:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def _settings() -> dict:
    return json.loads((HERE / "terminus2.json").read_text())["settings"]


def run(model, items_path, answers_path=None, limit=None, seeds: int = SEEDS) -> BenchmarkResult:
    """The scored pass: every item under each of `seeds` seeds. The controls play their scripted models once an item
    (seeds=1), since a script answers the same under every seed and each of its episodes must meet the control."""
    from harbor_judge.endpoint import Endpoint  # the judge's only; the agent's copy has none

    items = load_items(items_path, answers_path)
    if limit:
        items = items[:limit]
    effective = model.effective(PROTOCOL)
    endpoint = Endpoint(model, PROTOCOL)
    base = endpoint.start()
    # every episode of every item in one pass, seed by seed, so a set's episodes share the judge's load evenly
    episodes = [replace(item, seed_index=seed) for seed in range(1, seeds + 1) for item in items] if seeds > 1 else items
    try:
        records, out = _play(episodes, ["--api-base", base, "--max-input-tokens", str(model.max_model_len),
                                     "--max-output-tokens", str(min(PROTOCOL.max_new_tokens, effective.max_new_tokens))])
    finally:
        endpoint.stop()
    if endpoint.failed:
        # every reply after the failure was refused, so the pass's results are not the checkpoint's: no score
        raise RuntimeError(f"the engine failed during the pass: {endpoint.failed}")
    if seeds > 1:
        results, rewards, shares = _seed_results(items, records, seeds)
        primary, metrics, details = aggregate(results, rewards, shares, seeds)
    else:
        results, rewards = _results(items, records)
        primary, metrics, details = aggregate(results, rewards)
    run_record = json.loads((out / "run.json").read_text())
    execution = {"benchmark": NAME, "model_path": model.model_path,
                 "settings": {"max_model_len": model.max_model_len, "max_new_tokens": effective.max_new_tokens,
                              "thinking": effective.thinking, "concurrency": CONCURRENCY, "seeds": seeds,
                              "terminus2": run_record.get("terminus2"), "model_decode": model.describe()},
                 "endpoint": endpoint.describe(), "wall_seconds": run_record.get("wall_seconds"),
                 "n_items": len(results), "n_passed": sum(1 for r in results if r.ok),
                 "n_episodes": len(records), "n_episodes_passed": sum(1 for r in records if r.get("resolved")),
                 **_counts(records),
                 "load_seconds": model.load_seconds, "item_grades": item_grades(records)}
    return BenchmarkResult(primary_metric=primary, metrics=metrics, details=details, execution=execution, items=results)


def run_oracle(items_path, answers_path=None, limit=None) -> BenchmarkResult:
    """The judge's positive control: each item's own solution as Harbor's oracle agent runs it (solve.sh at
    /solution, with no terminal, as the agent user) in the item's box, then its test as in an episode; no model. An item
    without solution/solve.sh is "no_oracle". The same solution typed through Terminus-2 is a case of the controls
    (run_controls), the acceptance test of an item's build."""
    items = load_items(items_path, answers_path)
    if limit:
        items = items[:limit]
    records, out = _play(items, ["--oracle"])
    results, rewards = _results(items, records)
    primary, metrics, details = aggregate(results, rewards)
    run_record = json.loads((out / "run.json").read_text())
    execution = {"benchmark": NAME, "mode": "oracle", "settings": {"concurrency": CONCURRENCY},
                 "wall_seconds": run_record.get("wall_seconds"), "n_items": len(results),
                 "n_passed": sum(1 for r in results if r.ok), **_counts(records), "item_grades": item_grades(records)}
    return BenchmarkResult(primary_metric=primary, metrics=metrics, details=details, execution=execution, items=results)


def run_replay(items: list[Item], items_path, answers_path) -> BenchmarkResult:
    """Each item's reference solution typed and run through Terminus-2 by a scripted model, through the judge's own
    endpoint, episodes, boxes and verifier (harbor_judge/replay.py). An item without solution/solve.sh fails."""
    from harbor_judge.replay import ScriptedModel, folder_for

    with_solution = [i for i in items if "solve.sh" in ((i.answer or {}).get("solution") or {})]
    answers = {i.id: {"solution": i.answer["solution"], "cwd": i.cwd, "folder": folder_for(i.agent_user or i.user)}
               for i in with_solution}
    subset = Path(tempfile.mkdtemp(prefix="replay-")) / "items.jsonl"
    subset.write_text("".join(json.dumps({k: v for k, v in asdict(i).items() if k != "answer"}) + "\n"
                              for i in with_solution))
    result = run(ScriptedModel("replay", answers), subset, answers_path, seeds=1)
    result.execution["mode"] = "replay"
    missing = [i.id for i in items if i not in with_solution]
    if missing:
        result.execution["no_solution"] = missing
    return result


def run_controls(items_path, answers_path=None, limit=None) -> dict:
    """The judge's controls (verify.py's controls), two cases, each item played through Terminus-2 by a
    scripted model (harbor_judge/replay.py):
    - nop: the model marks the task complete at once, so the item's own test runs on its environment as it started.
      Every item must fail: an item that passes untouched scores a model for nothing.
    - replay: the model types the item's reference solution into the terminal and runs it, as an episode's commands
      are. Every item must pass, which proves its built environment under the harness, as the positive control, run with
      no terminal, doesn't: an editor, a pager or a prompt the solution waits on. The items inner.json's controls record
      under replay_exceptions, each with why, must fail instead, so an exception that has stopped failing shows."""
    from harbor_judge.replay import ScriptedModel

    nop = run(ScriptedModel("nop", {}), items_path, answers_path, limit, seeds=1)
    nop.execution["mode"] = "nop"
    items = load_items(items_path, answers_path)
    items = items[:limit] if limit else items
    exceptions = (INNER.get("controls") or {}).get("replay_exceptions") or {}
    expect = {str(i.id): "fail" if str(i.id) in exceptions else "pass" for i in items}
    return {"nop": (nop, "fail"), "replay": (run_replay(items, items_path, answers_path), expect)}
