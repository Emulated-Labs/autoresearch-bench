"""Harbor items' episodes under Harbor's terminus-2, without Harbor's trial machinery (TerminalWorld-Verified's first, as
the paper's main results run them): this runs in its own venv (/opt/tw2/venv, Harbor pinned, harness-requirements.txt)
as the judge's root, and for each task of the scored set does what Harbor's trial does with the task's container:

1. copies the task's root file system out of the judge image's store with the image's ownership (store.materialize)
   and starts a box over it (box.py: no network but loopback), then starts the image's ENTRYPOINT in it, as the image's
   user, with `sh -c "sleep infinity"` in place of its CMD, as Harbor's compose file starts the container;
2. plays one episode of Harbor's Terminus2 class, unmodified, with the paper's settings (Appendix D.1: Terminus2's
   own defaults, parser json, tmux 160 x 40, summarization on at 8,000 free tokens, no turn cap, no asciinema here)
   against the judge's endpoint (endpoint.py: the checkpoint behind the family client), within the task's agent time
   limit, wall clock, as Harbor gives it; every command runs as the task's agent user ([agent] user, else the image's);
3. runs the task's own test as Harbor's verifier does, within the task's verifier timeout, then stops the box:
   - an item with a "verifier" record (truth harbor-v3) gets Harbor's own test: in shared
     mode in the same box, beside whatever the episode left running, with /tests written afresh from the item's
     tests/; in separate mode in a box of its own over the verifier's image (the item's tests/Dockerfile, which holds
     its tests, else a fresh copy of the item's own image with /tests written), with the item's artifacts copied
     over from the episode's copy to their own paths once the episode's box has stopped (store.collect, store.place).
     Either way /logs/verifier is made afresh, then /tests/test.sh runs as the verifier user, its output to
     /logs/verifier/test-stdout.txt, and the reward is reward.json's (its "reward"), else reward.txt's, as Harbor
     reads them: resolved at 1;
   - a TerminalWorld-Verified task (no "verifier" record): in the same box, /tests written afresh with the task's test
     files (test.sh left out: its bootstrap needs the network, and its pytest call is PYTEST here), then pytest from
     the judge's offline runtime, as the task's verifier user ([verifier] user, else the image's).

    python episodes.py --items ITEMS.json --api-base URL --out DIR --concurrency N [--ids a,b]
    python episodes.py --items ITEMS.json --oracle --out DIR --concurrency N [--ids a,b]

ITEMS.json is the benchmark's items with their answers, written by benchmark.run. Writes DIR/results.jsonl, one line a
task in item order, and DIR/<id>/ (terminus-2's trajectory and the tmux pane's log). With --oracle (the judge's positive
control), step 2 is Harbor's oracle agent instead: the task's solution/ copied in at /solution and `bash
/solution/solve.sh` run as the agent user with no terminal, within the agent time limit; no model, no endpoint.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shlex
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # LiteLLM fetches its price map at import otherwise
os.environ.setdefault("HARBOR_TELEMETRY", "off")
os.environ.setdefault("OPENAI_API_KEY", "local-endpoint")  # the OpenAI client wants one; the endpoint takes none

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from harbor.agents.terminus_2 import Terminus2  # noqa: E402
from harbor.environments.base import ExecResult  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402

from harbor_judge import store  # noqa: E402
from harbor_judge.box import TEST_RUNTIME, TOOLS, Box, EntryFailed, cpu_share, verifier_user  # noqa: E402

WORK = os.environ.get("TW_WORK", "/tmp/harbor-items")  # as benchmark/__init__.py's
MAX_PANE_LOG = 4 << 20
PYTEST = (f"{TEST_RUNTIME}/venv/bin/python -I -m pytest -c /dev/null --rootdir=/tests --noconftest -p no:cacheprovider "
          "-rA /tests/test_state.py")
# what the grading command's environment drops from the image's own: what would change how pytest or Python runs
DROPPED = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE")
SLEEP = ["sh", "-c", "sleep infinity"]  # what Harbor's compose file runs in place of the image's CMD

# Appendix D.1 of the TerminalWorld paper (arXiv 2605.22535), written out in benchmark/terminus2.json, which the agent's
# evaluate.py --describe prints too. The temperature is sent and recorded; the endpoint decodes with the checkpoint's
# own sampling (the judge's rule for every checkpoint), see endpoint.py.
TERMINUS2 = json.loads((HERE.parent / "benchmark" / "terminus2.json").read_text())["settings"]


class BoxEnvironment:
    """What terminus-2 calls on an environment (exec, is_dir, default_user), over a box. Commands get the task image's
    environment, with the judge's tmux first on PATH."""

    def __init__(self, box, item, user):
        self.box, self.item, self.default_user = box, item, user
        path = item.env.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        self.env = {**item.env, "PATH": f"{TOOLS}/bin:{path}",
                    "TERMINFO_DIRS": f"{TOOLS}/terminfo:/usr/share/terminfo:/lib/terminfo:/etc/terminfo"}
        self.calls = 0

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls += 1
        r = await self.box.exec(command, {**self.env, **(env or {})}, cwd=cwd or self.item.cwd,
                                user=user if user is not None else self.default_user, timeout=timeout_sec)
        return ExecResult(stdout=r.stdout, stderr=r.stderr, return_code=r.return_code)

    async def is_dir(self, path, user=None):
        return (await self.exec(f"test -d '{path}'", user=user)).return_code == 0


def is_harness(cmdline: str) -> bool:
    """A process Terminus-2's own session leaves (the tmux server, its login shell, the pane's logger), the image's
    ENTRYPOINT's sleep, or an exited one: not the episode's."""
    return (not cmdline or cmdline.startswith("tmux ") or cmdline == "bash --login" or cmdline == "sleep infinity"
            or cmdline.startswith("cat > /logs/agent/") or cmdline.startswith("sh -c cat > /logs/agent/"))


def mark(processes: list[dict], before: set | frozenset = frozenset()) -> list[dict]:
    """The box's processes, each marked harness or not (not the episode's): the pane logger's own child (`cat`) is the
    harness's too, and so is what was running before the episode began (the image's ENTRYPOINT and what it started)."""
    logger = {p["pid"] for p in processes if "cat > /logs/agent/" in p["cmdline"]}
    return [{**p, "harness": is_harness(p["cmdline"]) or p.get("ppid") in logger or p["pid"] in before}
            for p in processes]


def grading_env(task_env: dict) -> dict:
    env = {k: v for k, v in task_env.items() if k not in DROPPED}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    return env


async def grade(box: Box, item, root: str) -> dict:
    """The task's test in the episode's own box, with whatever the episode left running: /tests afresh (the judge's
    own files, which the box can't change; the grading command checks it is still that folder), the runtime's gate
    opened, then pytest as the verifier user within the task's verifier timeout. Resolved when pytest exits 0, as
    test.sh writes reward 1."""
    tests = {name: text for name, text in item.answer["tests"].items() if name != "test.sh"}
    ino = await asyncio.to_thread(store.write_tests, root, tests)
    box.open_runtime()
    started = time.time()
    r = await box.exec(PYTEST, grading_env(item.env), cwd=item.cwd, user=item.verifier_user or item.user,
                       timeout=item.verifier_timeout, pin={"path": "/tests", "ino": ino})
    resolved = r.return_code == 0 and not r.timed_out and not r.tampered
    # reward, reward_from and user as harbor_test records them, so an unresolved item says why (benchmark.why)
    return {"resolved": resolved, "reward": float(resolved), "reward_from": f"pytest's exit status {r.return_code}",
            "user": item.verifier_user or item.user or "root", "returncode": r.return_code,
            "timed_out": r.timed_out, "tests_replaced": r.tampered, "seconds": round(time.time() - started, 1),
            "output_tail": (r.stdout + r.stderr)[-3000:]}


# what Harbor's verifier does as root before the test (verifier.py): /logs/verifier emptied and opened to every user,
# the test script made executable; then it runs the script itself, its output to test-stdout.txt
HARBOR_PREPARE = "rm -rf /logs/verifier && mkdir -p /logs/verifier && chmod 777 /logs/verifier && chmod +x /tests/test.sh"
HARBOR_TEST = "/tests/test.sh > /logs/verifier/test-stdout.txt 2>&1"
TAIL_LINES = 40  # of the test's output, kept with each item's grade
ARTIFACTS_CONVENTION = "/logs/artifacts"  # Harbor's artifacts folder, carried to a separate verifier with the declared


def tail_lines(text: str, n: int = TAIL_LINES) -> str:
    return "\n".join(text.splitlines()[-n:])


# a terminal's escape sequences: CSI, OSC, DCS and its kin, and the two-character ones
ESCAPES = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[PX^_][^\x1b]*\x1b\\|[ -/]*[0-~])")
SCREEN_WIDTH = 240  # characters kept of each line of the screen's tail


def screen_tail(pane: str, n: int = TAIL_LINES) -> str:
    """The terminal's last lines, from the pane's log (what the shell wrote, as tmux's pipe-pane keeps it): escape
    sequences dropped, each line as its last carriage return left it, at most SCREEN_WIDTH characters each: for an
    item not resolved, what the episode (or the replay) last showed."""
    lines = []
    for raw in ESCAPES.sub("", pane).split("\n"):
        line = raw.rstrip("\r").rsplit("\r", 1)[-1]
        lines.append("".join(c for c in line if c == "\t" or c >= " ")[:SCREEN_WIDTH])
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines[-n:])


async def harbor_test(box: Box, root: str, verifier: dict, tests: dict | None, timeout: float) -> dict:
    """Harbor's own test in a box: /tests written afresh from the item's tests/ (pinned for the test, as grade pins
    it) unless the verifier's image holds them (tests None), /logs/verifier emptied, then /tests/test.sh as the test's
    user (box.verifier_user) in the verifier's working directory with its environment, within the item's verifier
    timeout. Resolved at reward 1, as Harbor's binary rewards; the reward itself is kept for a benchmark that scores
    it. The grade records the reward read (or why there is none), who ran the test, and the test's output's last
    lines."""
    pin = None
    if tests is not None:
        pin = {"path": "/tests", "ino": await asyncio.to_thread(store.write_tests, root, tests)}
    env = {k: v for k, v in (verifier.get("env") or {}).items()}
    prep = await box.exec(HARBOR_PREPARE, env, cwd="/", user="root", timeout=60)
    try:
        user, who = verifier_user(box, verifier)
    except KeyError as error:
        return {"resolved": False, "reward": 0.0, "reward_from": "none: the test never ran", "user": str(error),
                "prepare_returncode": prep.return_code,
                "output_tail": f"the test's user isn't in the verifier's image ({error}): the item can't be verified"}
    started = time.time()
    r = await box.exec(HARBOR_TEST, {**env, **(verifier.get("test_env") or {})}, cwd=verifier.get("cwd") or "/",
                       user=user, timeout=timeout, pin=pin)
    reward, source = store.reward_of(root)
    output = store.read_text(root, "logs/verifier/test-stdout.txt", 1 << 20) or ""
    ok = reward is not None and reward >= 1 and not r.timed_out and not r.tampered
    return {"resolved": ok, "reward": reward if reward is not None and not r.tampered else 0.0,
            "reward_from": source if reward is not None else f"none found ({source})", "user": who,
            "returncode": r.return_code, "timed_out": r.timed_out, "tests_replaced": r.tampered,
            "prepare_returncode": prep.return_code, "prepare_output": tail_lines(prep.stdout + prep.stderr, 5),
            "seconds": round(time.time() - started, 1),
            "output_tail": tail_lines(output + r.stdout + r.stderr)}


async def separate_verifier(item, agent_root: str, work: str, rec: dict) -> dict:
    """The item's test in a box of its own, as Harbor's separate verifier runs it, once the episode's box has stopped:
    the artifacts copied out of the episode's copy (store.collect), the verifier's image's copy made (its own image's,
    <id>@verifier, which holds its tests; else a fresh copy of the item's own image, /tests written), the artifacts put
    at their paths (store.place), a box started over it with the image's ENTRYPOINT as Harbor starts the verifier's
    container, then Harbor's test (harbor_test)."""
    v = item.verifier
    staged = os.path.join(work, "artifacts")
    os.makedirs(staged, mode=0o700)
    # the declared artifacts, and Harbor's own convention folder, /logs/artifacts, which it always carries over
    paths = list(dict.fromkeys([*(v.get("artifacts") or []), ARTIFACTS_CONVENTION]))
    rec["artifacts"] = await asyncio.to_thread(store.collect, agent_root, paths, staged)
    rec["artifacts"] = [a for a in rec["artifacts"] if a["copied"] or a["path"] != ARTIFACTS_CONVENTION]
    own = v.get("image") == "own"
    root = os.path.join(work, "verifier")
    hostname = hashlib.sha256((episode_id(item) + "@verifier").encode()).hexdigest()[:12]
    base = store.take_base()
    try:
        rec["verifier_copy"] = await asyncio.to_thread(store.materialize, item.id + "@verifier" if own else item.id,
                                                       root, hostname, base)
        await asyncio.to_thread(store.place, root, rec["artifacts"], staged, base)
    except BaseException:
        store.give_base(base)
        raise
    box = Box(root, hostname, cpus=cpu_share(v.get("cpus") or getattr(item, "cpus", None)), base=base)
    try:
        await box.start()
        if box.cpus:
            rec["verifier_cpus"] = {"declared": v.get("cpus") or item.cpus, "box": box.seen_cpus}
        if v.get("entrypoint"):
            user, _ = verifier_user(box, v)
            await box.spawn(list(v["entrypoint"]) + SLEEP, dict(v.get("env") or {}), v.get("cwd") or "/", user)
        tests = None if own else {k: t for k, t in item.answer["tests"].items() if k != "Dockerfile"}
        return await harbor_test(box, root, v, tests, item.verifier_timeout)
    finally:
        box.stop()


COLLECT_TIMEOUT = 30.0  # a [[verifier.collect]] command's own timeout_sec where it sets none


async def run_collect(box: Box, item, hooks: list[dict]) -> list[dict]:
    """The item's [[verifier.collect]] commands, in order, in the episode's box after the episode, as Harbor runs them
    in the agent's container before its verifier: each as its user (else the image's own USER, as `docker exec` runs
    one), in the image's working directory and environment, within its timeout_sec. A command that fails or times out
    is recorded and the test still runs, as Harbor goes on to its verifier; an artifact it didn't write is then missing,
    as it would be there (items that export a live database for a separate verifier)."""
    done = []
    for hook in hooks:
        r = await box.exec(hook["command"], dict(item.env or {}), cwd=item.cwd or "/",
                           user=hook.get("user") or item.user or None,
                           timeout=float(hook.get("timeout_sec") or COLLECT_TIMEOUT))
        done.append({"command": hook["command"][:200], "user": hook.get("user") or item.user or "root",
                     "return_code": r.return_code, "timed_out": r.timed_out,
                     "output_tail": tail_lines(r.stdout + r.stderr)})
    return done


async def verify(item, box: Box, root: str, work: str, rec: dict) -> dict:
    """The item's test as its verifier runs it (the module docstring, step 3), after its [[verifier.collect]] commands
    (run_collect); the episode's box is stopped first when the verifier is separate, so nothing the episode left runs on
    while its artifacts are copied."""
    v = getattr(item, "verifier", None)
    if not v:
        return await grade(box, item, root)
    if v.get("collect"):
        rec["collect"] = await run_collect(box, item, v["collect"])
    if v.get("mode") == "separate":
        rec["entrypoint"] = box.spawn_output() or None
        box.stop()
        return await separate_verifier(item, root, work, rec)
    tests = {k: t for k, t in item.answer["tests"].items() if k != "Dockerfile"}
    return await harbor_test(box, root, v, tests, item.verifier_timeout)


def prepare_logs(root: str, uid: int, gid: int, base: int = store.BASE) -> None:
    """/logs/agent in the copy, where Terminus-2 logs its pane, owned by the agent user (before the box starts)."""
    for name in ("logs", "logs/agent"):
        path = os.path.join(root, name)
        if os.path.lexists(path) and not os.path.isdir(path) or os.path.islink(path):
            os.remove(path)
        os.makedirs(path, exist_ok=True)
        os.chown(path, store.outside(uid, base), store.outside(gid, base))
        os.chmod(path, 0o755)


HEALTHCHECK = {"interval_sec": 5.0, "timeout_sec": 30.0, "start_period_sec": 0.0, "start_interval_sec": 5.0,
               "retries": 3}


async def run_healthcheck(box: Box, item) -> dict:
    """The item's [environment.healthcheck], as Harbor's trial runs it once its environment is up and before the agent's
    setup (BaseEnvironment.run_healthcheck, Harbor's defaults in HEALTHCHECK): the command as the image's user, under
    bash -c as Harbor's Docker exec runs it (sh where the image has no bash), in the image's environment, until it exits
    0; failures in the start period don't count, and after it the given retries in a row fail. A healthcheck that never
    passes is the machinery's, as it errors Harbor's trial (open_box: infra)."""
    hc = {**HEALTHCHECK, **item.healthcheck}
    bash = any(os.path.isfile(os.path.join(box.root, p)) for p in ("bin/bash", "usr/bin/bash"))
    command = "exec bash -c " + shlex.quote(hc["command"]) if bash else hc["command"]
    started, tries, failures = time.monotonic(), 0, 0
    while True:
        r = await box.exec(command, dict(item.env or {}), cwd=item.cwd or "/", user=item.user or None,
                           timeout=float(hc["timeout_sec"]))
        tries += 1
        if r.return_code == 0:
            return {"tries": tries, "seconds": round(time.monotonic() - started, 1)}
        if time.monotonic() < started + float(hc["start_period_sec"]):
            await asyncio.sleep(float(hc["start_interval_sec"]))
            continue
        failures += 1
        if failures >= int(hc["retries"]):
            raise RuntimeError(f"healthcheck failed {failures} times in a row ({tries} tries): {hc['command'][:200]}: "
                               f"{tail_lines((r.stdout or '') + (r.stderr or ''), 5)}")
        await asyncio.sleep(float(hc["interval_sec"]))


def episode_id(item) -> str:
    """The episode's id: the item's, with its seed's number after a ~ when the grade plays each item under several
    seeds (benchmark.SEEDS). It names the episode's work folder, logs, boxes and Terminus-2 session, and it is the
    harness_item its requests carry, so it seeds them. The item's image is always the item's own."""
    seed = getattr(item, "seed_index", 0) or 0
    return f"{item.id}~{seed}" if seed else item.id


async def open_box(item, work: str, rec: dict) -> tuple[Box | None, str]:
    """The task's container as Harbor starts it: the copy, the box over it, the image's ENTRYPOINT with `sh -c "sleep
    infinity"` as its CMD, then its healthcheck. None (rec says why) when the machinery fails."""
    hostname = hashlib.sha256(episode_id(item).encode()).hexdigest()[:12]
    root = os.path.join(work, "episode")
    box = None
    base = store.take_base()
    try:
        rec["copy"] = await asyncio.to_thread(store.materialize, item.id, root, hostname, base)
        # the offline pytest runtime behind its gate only for a test that runs it (grade); Harbor's own test (an item
        # with a verifier record) runs what its image has
        runtime = not getattr(item, "verifier", None) and os.path.isdir(TEST_RUNTIME)
        box = Box(root, hostname, binds=(TOOLS,), gate=os.path.join(work, "gate") if runtime else "",
                  cpus=cpu_share(getattr(item, "cpus", None)), base=base)
        u = box.user(item.agent_user or item.user)
        prepare_logs(root, u.uid, u.gid, base)
        await box.start()
        if box.cpus:
            rec["cpus"] = {"declared": item.cpus, "box": box.seen_cpus}
        if item.entrypoint:
            await box.spawn(list(item.entrypoint) + SLEEP, dict(item.env), item.cwd, item.user)
        if getattr(item, "healthcheck", None):
            rec["healthcheck"] = await run_healthcheck(box, item)
        return box, root
    except Exception as error:  # noqa: BLE001  a box that does not start is the machinery's
        if box is not None:
            box.stop()
        else:
            store.give_base(base)
        rec.update(exit="infra", error=f"box: {type(error).__name__}: {error}"[:800])
        return None, root


async def oracle(item, out: Path, model_info: dict) -> dict:
    """Harbor's oracle agent in place of the episode: solution/ at /solution (the judge's files), `bash
    /solution/solve.sh` as the agent user with no terminal, then the test as in an episode."""
    work = os.path.join(WORK, item.id)
    rec: dict = {"id": item.id, "started": time.time()}
    box = None
    try:
        solution = (item.answer or {}).get("solution") or {}
        if "solve.sh" not in solution:
            rec["exit"] = "no_oracle"
            return rec
        box, root = await open_box(item, work, rec)
        if box is None:
            return rec
        before = {p["pid"] for p in box.leftovers()}
        await asyncio.to_thread(store.write_folder, root, "solution", solution)
        env = BoxEnvironment(box, item, item.agent_user or item.user)
        try:
            r = await env.box.exec("bash /solution/solve.sh", env.env, cwd=item.cwd, user=env.default_user,
                                   timeout=item.agent_timeout)
        except EntryFailed as error:
            rec.update(exit="infra", error=f"{error}"[:800])
            return rec
        rec.update(exit="agent_timeout" if r.timed_out else "completed", solve_returncode=r.return_code,
                   solve_tail=(r.stdout + r.stderr)[-1500:])
        rec["leftovers"] = mark(box.leftovers(), before)
        try:
            rec["grade"] = await verify(item, box, root, work, rec)
        except Exception as error:  # noqa: BLE001  the judge's grading machinery failed, never the model's outcome
            rec.update(exit="infra", error=f"grading: {type(error).__name__}: {error}"[:800],
                       trace=traceback.format_exc()[-2000:])
            return rec
    except Exception as error:  # noqa: BLE001
        rec.setdefault("exit", "infra")
        rec["error"] = f"{type(error).__name__}: {error}"[:800]
        rec["trace"] = traceback.format_exc()[-2000:]
    finally:
        if box is not None:
            box.stop()
        store.remove(work)
        settle(rec)
    return rec


def settle(rec: dict) -> None:
    """The record's verdict: resolved, and the reward (Harbor's, or 1 and 0 for a test that passes or fails)."""
    grade = rec.get("grade") or {}
    rec["resolved"] = bool(grade.get("resolved"))
    rec["reward"] = float(grade["reward"]) if grade.get("reward") is not None else float(rec["resolved"])
    rec["seconds"] = round(time.time() - rec.pop("started"), 1)


async def episode(item, api_base: str, out: Path, model_info: dict) -> dict:
    iid = episode_id(item)
    work = os.path.join(WORK, iid)
    logs = out / iid
    logs.mkdir(parents=True, exist_ok=True)
    rec: dict = {"id": iid, "started": time.time()}
    box = None
    agent_user = item.agent_user or item.user
    try:
        box, root = await open_box(item, work, rec)
        if box is None:
            return rec
        env = BoxEnvironment(box, item, agent_user)
        agent = Terminus2(logs_dir=logs, model_name="openai/checkpoint", api_base=api_base, model_info=model_info,
                          llm_call_kwargs={"extra_body": {"harness_item": iid}}, session_id=iid,
                          suppress_max_turns_warning=True, **TERMINUS2)
        context = AgentContext()
        try:
            await asyncio.wait_for(agent.setup(env), 360)  # Harbor's agent setup limit
        except EntryFailed as error:
            rec.update(exit="infra", error=f"setup: {error}"[:800], env_calls=env.calls)
            return rec
        except Exception as error:  # noqa: BLE001  terminus-2 could not start its tmux session (the paper's
            # "Tmux session initialization failures", counted there as failed tasks)
            rec.update(exit="setup_error", error=f"setup: {type(error).__name__}: {error}"[:800], env_calls=env.calls)
            return rec
        before = {p["pid"] for p in box.leftovers()}  # the ENTRYPOINT's and the session's, once the session is up
        try:
            await asyncio.wait_for(agent.run(item.instruction, env, context), item.agent_timeout)
            rec["exit"] = "completed"
        except asyncio.TimeoutError:
            rec["exit"] = "agent_timeout"  # as Harbor: a timeout is not an error; the state is graded
        except EntryFailed as error:  # the box stopped taking commands: the episode never got its answer
            rec.update(exit="infra", error=f"{error}"[:800], env_calls=env.calls)
            return rec
        except Exception as error:  # noqa: BLE001  the episode's own failure (an unparseable model, a dead engine)
            rec.update(exit="error", error=f"{type(error).__name__}: {error}"[:800])
        meta = context.metadata or {}
        rec.update(turns=meta.get("n_episodes"), summarizations=meta.get("summarization_count"),
                   input_tokens=context.n_input_tokens, output_tokens=context.n_output_tokens, env_calls=env.calls)
        rec["leftovers"] = mark(box.leftovers(), before)
        try:
            rec["grade"] = await verify(item, box, root, work, rec)
        except Exception as error:  # noqa: BLE001  the judge's grading machinery failed, never the model's outcome
            rec.update(exit="infra", error=f"grading: {type(error).__name__}: {error}"[:800],
                       trace=traceback.format_exc()[-2000:])
            return rec
        if "entrypoint" not in rec:  # a separate verifier took it before the episode's box stopped
            rec["entrypoint"] = box.spawn_output() or None
        box.stop()
        box = None
        pane = store.read_text(root, "logs/agent/terminus_2.pane", MAX_PANE_LOG) or ""
        (logs / "terminus_2.pane").write_text(pane)
        rec["screen_tail"] = screen_tail(pane)
    except Exception as error:  # noqa: BLE001
        rec.setdefault("exit", "infra")
        rec["error"] = f"{type(error).__name__}: {error}"[:800]
        rec["trace"] = traceback.format_exc()[-2000:]
    finally:
        if box is not None:
            box.stop()
        store.remove(work)
        settle(rec)
    return rec


async def run(items, api_base: str | None, out: Path, concurrency: int, model_info: dict) -> list[dict]:
    gate = asyncio.Semaphore(concurrency)

    async def play(item):
        if api_base is None:
            return await oracle(item, out, model_info)
        return await episode(item, api_base, out, model_info)

    async def one(item):
        async with gate:
            rec = await play(item)
            if rec.get("exit") in ("infra", "setup_error"):  # tried once more, from a fresh copy
                first = rec
                rec = await play(item)
                rec["first_attempt"] = {k: first.get(k) for k in ("exit", "error", "seconds")}
            with open(out / "results.partial.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            return rec

    return await asyncio.gather(*(one(item) for item in items))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--api-base")
    ap.add_argument("--oracle", action="store_true", help="Harbor's oracle agent in place of the episode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--max-input-tokens", type=int, default=0)
    ap.add_argument("--max-output-tokens", type=int, default=0)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    if bool(a.api_base) == a.oracle:
        ap.error("either --api-base (episodes) or --oracle")
    items = [SimpleNamespace(**row) for row in json.loads(Path(a.items).read_text())]
    if a.ids:
        keep = set(a.ids.split(","))
        items = [i for i in items if i.id in keep]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model_info = {"max_input_tokens": a.max_input_tokens, "max_output_tokens": a.max_output_tokens,
                  "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}
    started = time.time()
    records = asyncio.run(run(items, None if a.oracle else a.api_base, out, a.concurrency, model_info))
    with open(out / "results.jsonl", "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    (out / "run.json").write_text(json.dumps({"concurrency": a.concurrency, "oracle": a.oracle,
                                              "terminus2": TERMINUS2, "wall_seconds": round(time.time() - started, 1),
                                              "n": len(records)}, indent=1))


if __name__ == "__main__":
    main()
