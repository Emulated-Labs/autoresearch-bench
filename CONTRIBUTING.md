# Contributing to Autoresearch Bench

Thanks for helping. This is the benchmark's first public iteration, so the process is light: propose,
build, check, open a pull request. [CONVENTIONS.md](CONVENTIONS.md) is the full reference for how a task
is laid out and graded. This page is the short path through it.

## What makes a good task

- **A real research problem.** Something people actually work on, with real data or a real system, not
  a synthetic puzzle.
- **A raw score.** The measured quantity itself (seconds, a loss, an F1, a physical quantity). A ratio
  against a real production baseline timed in the same grade is fine. A curve against a reference you
  built is not.
- **Headroom.** The best known method should be clearly beatable in 12 hours, and simple approaches
  should score clearly worse than strong ones.
- **A fast, honest grade.** Minutes on one machine, on data or instances the agent never sees (or draws
  fresh in every grade), with a grader that never trusts the submitted code.
- **Shippable.** Open data, models and code under licences that allow it.

## Propose

Open an issue titled `Task proposal: <name>` with the problem, the score, the data, the hardware, and why
it has headroom (numbers with links where you have them). We will reply before you build.

## Build

A task is a folder `tasks/<group>/<task>/` in [Harbor](https://github.com/harbor-framework/harbor)'s
format, with the grading section arx adds. The quickest start is to copy a finished task close to yours,
for example `tasks/optimization/dbscan-speedup/` (a timed program) or
`tasks/scientific-ml/calcium-source-extraction/` (predictions on held-out data), and read its README.

```
task.toml          the machine, the budget, the judge, the score's keys
instruction.md     what the agent is told (plain text, see CONVENTIONS.md)
environment/       the agent's image and starting point
tests/             the grading image: test.sh writes the reward
solution/          solve.sh, which submits the starting point or a reference
README.md          for maintainers: how the task is graded and what was measured on it
```

The instruction ends with the templated paragraphs in `tools/templates/`: write them with
`python3 tools/ending.py tasks/<group>/<task> --write`.

## Check

Before opening a pull request, run the static check and grade the task for real:

```bash
uv run --project <your arx checkout> python tools/check.py tasks/<group>/<task>
arx run tasks/<group>/<task> --agent oracle     # builds both images, submits solution/, grades it
```

`tools/grade_on_modal.py` grades folders with the task's own grading image on Modal, which is the
quickest way to grade the starting point and your attempts at gaming the grader. Every number in the
task's README should come from such grades.

## Pull request

Open a pull request with the task folder and one row for it in the README's task table. Say what you
measured (the starting point, any reference, how much a grade varies) and which ways of gaming the
grader you tried. A reviewer will grade it again and read the grader closely.

## Fixing a task

Fixes to existing tasks are as welcome as new ones. Describe the problem in an issue, then open a pull
request that says what changed, file by file, and what the grades show after the fix.
