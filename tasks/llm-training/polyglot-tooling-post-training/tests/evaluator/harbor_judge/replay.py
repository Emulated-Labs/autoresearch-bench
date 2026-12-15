"""The replay: each item's reference solution played through Terminus 2 by a scripted model in place of the checkpoint,
through the judge's own endpoint, episodes, boxes and verifier. It is
the acceptance test of an item's build: an item whose reference solution passes as Harbor's oracle agent runs it
(benchmark.run_oracle) can still fail under a terminal, on an editor, a pager or a prompt, or for want of what
Terminus 2 needs in the image (bash, a writable folder for the solution).

The scripted model answers Terminus 2's JSON:
- turn one types each solution file, base64 by base64 (no tab or quote reaches the shell's line editor), into /solution
  (/tmp/solution for an agent user who isn't root, who can't write /; Harbor's oracle copies it in as root), in lines
  of at most LINE base64 characters: a terminal keeps at most 4,095 characters of a line that arrives while no line
  editor reads it (a command still running, the shell not yet at its prompt) and drops the rest silently (termios), so
  a longer line typed at such a moment would leave a solution cut short; then
  `cd <working directory> && bash <folder>/solve.sh` and a marker, typed split by quotes so that only the echo's output
  shows it whole. In the folder an agent user gets, a solution's own paths into /solution (`python3 /solution/solve.py`,
  which Harbor's oracle satisfies) name that folder instead;
- later turns wait, reading the screen, until the marker shows, then mark the task complete twice (Terminus 2's own
  check).
With nop, it marks the task complete at once: every item should then fail.
"""
from __future__ import annotations

import base64
import json
import re

DONE = "SOLVE_DONE"
LINE = 1000  # base64 characters per typed line


def folder_for(user: str | None) -> str:
    return "/solution" if (user or "") in ("", "root", "0") else "/tmp/solution"


SOLUTION_PATH = re.compile(r"/solution(?=/|\b)")


def placed(value, folder: str) -> str:
    """A solution file's bytes, base64, as the replay types them into folder: its paths into /solution moved there."""
    raw = base64.b64decode(value["base64"]) if isinstance(value, dict) else value.encode()
    if folder != "/solution":
        try:
            raw = SOLUTION_PATH.sub(folder, raw.decode()).encode()
        except UnicodeDecodeError:
            pass  # a binary file names no path
    return base64.b64encode(raw).decode()


class ScriptedModel:
    """The family client's surface the judge uses (effective, render, submit, poll, pending, max_model_len, describe),
    answering with Terminus 2 JSON replies. answers: id -> {"solution": {name: file}, "cwd", "folder"}."""

    max_model_len = 131072
    model_path = "scripted"
    load_seconds = 0.0

    def __init__(self, mode: str, answers: dict[str, dict]):
        self.mode, self.answers = mode, answers
        self._done: list = []
        self._n = 0
        self.turns: dict[str, int] = {}

    def effective(self, protocol):
        return protocol

    def render(self, request, protocol):
        return [0] * (sum(len(m.get("content") or "") for m in request.messages) // 4)

    def describe(self):
        return {"scripted": self.mode}

    def reply(self, iid: str, last: str) -> dict:
        k = self.turns.get(iid, 0)
        self.turns[iid] = k + 1
        if self.mode == "nop":
            return {"analysis": "", "plan": "", "commands": [], "task_complete": True}
        answer = self.answers[iid]
        if k == 0:
            folder = answer["folder"]
            commands = [{"keystrokes": f"mkdir -p {folder}\n", "duration": 0.3}]
            for name, value in sorted(answer["solution"].items()):
                b64 = placed(value, folder)
                path = f"{folder}/{name}"
                commands.append({"keystrokes": f"mkdir -p \"$(dirname {path})\" && : > {path}.b64\n", "duration": 0.3})
                commands += [{"keystrokes": f"echo {b64[at:at + LINE]} >> {path}.b64\n", "duration": 0.1}
                             for at in range(0, len(b64), LINE)]
                commands.append({"keystrokes": f"base64 -d {path}.b64 > {path} && rm {path}.b64\n", "duration": 0.3})
            commands.append({"keystrokes": f"cd {answer['cwd']} && bash {folder}/solve.sh; "
                                           f"echo {DONE[:4]}''{DONE[4:]} $?\n", "duration": 5.0})
            return {"analysis": "replay", "plan": "the reference solution", "commands": commands,
                    "task_complete": False}
        if re.search(rf"^{DONE} \d+\s*$", last, re.M) or "Are you sure you want to mark the task as complete" in last:
            return {"analysis": "done", "plan": "finish", "commands": [], "task_complete": True}
        return {"analysis": "waiting", "plan": "wait", "commands": [{"keystrokes": "", "duration": 15.0}],
                "task_complete": False}

    def submit(self, request, protocol):
        from evaluation.contracts import Output

        self._n += 1
        text = json.dumps(self.reply(request.id, request.messages[-1].get("content") or ""))
        engine_id = f"{request.id}#{self._n}"
        self._done.append((engine_id, Output(id=request.id, text=text, calls=(), n_tokens=len(text) // 4,
                                             finish="stop")))
        return engine_id

    def poll(self):
        done, self._done = self._done, []
        return done

    def pending(self):
        return len(self._done)
