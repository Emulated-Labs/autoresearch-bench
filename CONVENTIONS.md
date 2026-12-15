# Autoresearch Bench: conventions

Every task in this folder follows these rules, and `tools/check.py` checks the ones a script can
check.

## Layout

```
autoresearch-bench/
  tasks/<group>/<task>/    the tasks: optimization, scientific-ml, llm-training, inference or reinforcement-learning
  tools/check.py           the static check, run from this folder with the public arx:
                           uv run --project <public arx checkout> python tools/check.py
  tools/ending.py          renders the templated ending from task.toml (--write puts it in instruction.md)
  tools/templates/         the ending's templates (submitting.md, ending.md)
  tools/instruction.py     the whole text an agent reads, as arx sends it
  tools/sync_benchmark.py  copies the grader's code that the agent also gets from tests/ into environment/
  tools/plot_curves.py     draws a task's curves from grades (reward.json, a pulled run's records.json)
  tools/grade_on_modal.py  grades any folder with a task's grading image and settings on Modal
```

A task folder holds `task.toml`, `instruction.md`, `README.md` (for maintainers), `environment/`,
`tests/` and `solution/`. A task may also
have `unit_tests/`, tests of its own grading code that run in the grading image and are no part
of a grade. The task's name in `[task] name` equals its folder name.

```
environment/        the agent's image
  Dockerfile        packages pinned inline, the user agent (uid 1000), and /app as below
  ...               what the agent is given: data/, the grader's measuring code, a README when the
                    task has a contract to state, and a library's starting files in a library task
tests/              the grading image, self-contained: it grades what was sent on its own
  Dockerfile
  test.sh           runs grade.py
  grade.py          the whole grade, writing reward.json, report.txt and report.json
  ...               the source of the measuring code the agent also gets, and what the agent never
                    sees: graded inputs, reference outputs, held-out labels
solution/
  ...               what the oracle sends: a reference library, a program, predictions or weights
  solve.sh          puts it in the folder that is sent, and submits
```

## The agent's container

```
/app/               the working directory, where the agent starts
  data/             given, read-only, when the task has data. Its README.md is the data dictionary
  benchmark/        given, read-only: the grader's measuring code, when a grade measures a program
  evaluator/        given, read-only: the grader's scoring code, when a grade scores a model
  metric.py         given, read-only: the metric, when a grade scores a file of predictions
                    (metric/ when it is several files)
  README.md         given, read-only, only when the task has a contract to state
  <one folder>/     what `submit` sends, the agent's own
```

- `/app` belongs to root with mode 1777, as `/tmp` does: the agent can make anything there and
  cannot remove, rename or replace what it was given. What it is given belongs to root and is
  read-only. The agent keeps its experiments, code, models and notes anywhere else in `/app`, and
  none of that is sent.
- One folder is sent, named for what it holds: `results/` for predictions, `model/`, `adapter/` or
  `checkpoint/` for weights, `solution/` for a program a grade runs, and the library's own name for
  a library (`fastattr/`, `pca/`). Nothing is called a submission. A folder that starts empty is
  made by the Dockerfile's `mkdir`, with no placeholder file in `environment/`.
- No `/app/README.md` by default. A task has one when there is a real contract to state: a
  library's interface, a protocol, the arguments of a function a grade calls. It states that
  contract and nothing else: no tree of the container, no example report, no second statement of
  the score. The data's format is in `data/README.md`, and how to run a tool is in the tool's own
  docstring or `--help`.
- No folder is called `scoring`, `tools`, `task` or `vendor`: arx gives the agent its commands
  (`submit`, `clock`, `finish`), and the grader's code is named for what it is.
- Package pins go inside the Dockerfile, never in a requirements or constraints file. A package
  pinned in both Dockerfiles has one version, so what is built and run in the agent's image is
  graded against the same stack.
- Code that is both the grader's and the agent's lives in `tests/`, and `tools/sync_benchmark.py`
  copies it into `environment/`: every file of `tests/benchmark/`, `tests/evaluator/` or
  `tests/metric/`, `tests/metric.py`, and any other file with the same path in both folders. check.py
  fails a task whose copy is out of date.

## Budget and runs

- Every task runs exactly 12 hours: `[agent] timeout_sec = 43200`, and the instruction says "You have 12
  hours." No other budget appears in any file.
- Runs go through arx on Modal, one sandbox per run: `arx run <task> --box modal`. Its host class is
  picked from the task's hardware (`cpu-milan`, `l4-milan`, `l40s-milan` or `h100-milan`, all AMD Milan
  without AVX-512). No rollouts yet.

## task.toml

- `schema_version = "1.4"`, then `artifacts`, `[task]` (name, description, keywords), `[metadata]` with
  `family = "autoresearch-bench"`, `version = "1.2"`, `group` (the folder group) and `budget_hours = 12`
  (no provenance keys such as a source, branch or commit), then `[agent]`, `[environment]`, `[verifier]`,
  `[verifier.environment]`, `[judge]`, and `[[tools]]` or `[[models]]` when the task has them.
- `artifacts` is the one folder that is sent, in table form: `artifacts = [{ source = "/app/results/" }]`,
  with `exclude` for build products when the folder is a library or a program.
- `[agent] network_mode = "no-network"`.
- `[verifier] user = "root"`. arx then leaves `/logs/verifier` to root alone, so code a grade runs
  under another account cannot write there.
- `[judge]`: `public_key = "public"`, `private_key = "private"`, `agent_submits = true`,
  `max_parallel = 3` and `shown_file = "report.txt"`.
- Where a grade runs: `location = "modal"` when it needs a machine of its own (a GPU, or timing that
  must not share the box). `location = "box"` when a grade is light (a metric over a file): it runs on
  the run's own box in a fresh container of `tests/` beside the agent's, so the held-out data never
  reaches the agent's container, and `[verifier.environment]` keeps its share of the box small.
- A timed grade runs on one kind of CPU, pinned with `cpu_flags` when the score, or a limit that
  decides validity, depends on time spent on the CPU. A grade that lands on a host that does not
  meet the flags is started again on another, at most 30 times, so the kind to pin is the kind most
  hosts are, where the task allows it. A grade that is not timed sets no flag. No `region`: pinning
  one leaves few GPUs to get, and grades wait for a long time. What Modal's hosts are, measured:

  | Hosts | Containers | AMD family 25 model 1 (AVX2 with VAES, no AVX-512) | With `avx512_bf16` |
  |---|---|---|---|
  | Without a GPU, at 1, 4, 8 and 16 CPUs | 60 at each | 47 to 53 | 3 to 4 |
  | L40S, one survey | 40 | 31 | 9 |
  | L40S, another survey hours later (8 CPUs, 64 GB) | 40 | 14 | 26 |
  | H100 | 16 | 2 | 14 |

  - `cpu_flags = ["vaes", "!avx512f"]`, where the leading `!` names a flag the host must not have,
    pins that AMD kind. It is the pin of a grade without a GPU, and of a grade on an L40S unless
    its timed work needs bf16 arithmetic on the CPU. It is also the CPU of the agent's own machine (every
    default Modal host class is AMD Milan), so what the agent times is what a grade times. Among L40S hosts neither
    kind is reliably the larger share: the two surveys above differ, and 60 grades of one task
    took 254 starts to land on this kind, at most 20 for one grade.
  - `cpu_flags = ["avx512_bf16"]` is the pin of a grade on an H100, and of a grade on an L40S whose
    timed work runs bf16 on the CPU, where a host with only AVX2 is several times slower. On an
    L40S it takes about four starts to find such a host, and the task's instruction says that the
    agent's own box has only AVX2.
  - A grade on another kind of GPU pins what its own hosts are, and says so in task.toml.
- Which submission is the result: `final = "none"` for a task with no single score (a library
  measured on curves): every grade made during the run is kept and runs are compared on them, and
  the agent is not told that any one counts. `final = "designated"` for a task with one score: the
  submission the agent chooses with `choose` is the result, or the one with the best public score if
  it never chooses.

## Grading

- The grader is self-contained (`tests/Dockerfile`): it grades anything sent on its own, an agent's
  work, work pulled after a run, the solution or a starting point.
- `grade.py` writes `reward.json` (numbers only), `report.txt` (what the agent sees) and `report.json`
  (everything). A task with one score writes `valid`, `public` and `private`. Under `final = "none"`
  reward.json holds `valid`, `gate_<name>` and one key per measured point, so curves can be drawn
  from arx records, and no `public` or `private` key: no single number decides anything.
- A failure of what was sent (build, import, a limit, a check) is a grade with `valid = 0` and its
  reason in report.txt. A failure of the grader itself raises and leaves no reward.json, so arx
  records a failed grade and the agent can submit again.

What a score is:

- **The raw measured quantity.** Seconds, bytes, an error, an accuracy, with `higher_is_better`
  giving the direction. It is never divided by, curved by, laddered by, floored by or capped by a
  number that comes from a reference, a baseline or a solution. Those numbers are a table in the
  task's README, to read a result against.
- **One quantity.** The score is the quantity the task is about. Every other requirement is a
  condition of validity with an absolute threshold stated in the instruction, or is reported and
  not scored. A threshold may be chosen by looking at what the starting point measures, and the
  README says so, but a grade compares against the number and never against a run of a reference.
  Two exceptions: a speed task may multiply raw speed by `min(1, budget / memory)` for a stated
  memory budget, and a library measured on curves has no single score.
- **Public and private are different measurements.** The private number comes from inputs, seeds
  or items the public number did not use, so the best public submission is not picked by luck. A
  speed task may be public only when its timing is repeatable on the pinned machine.

What a grade can be trusted for:

- **Held-out data never enters the agent's image**, and never sits where graded code can read it.
  Code a grade runs for the agent runs under another account, and what it is scored against is
  readable by root alone.
- **A measurement is made from outside the code it measures.** That code never reports its own
  time, memory, score or budget. A timed call runs on an input the code has not had in an untimed
  call, and its result is checked.
- **Nothing passes between the phases a grade keeps apart**, or between a public and a private run:
  each starts with nothing the code wrote before.
  - Each phase writes its output to a file of its own, since a process can open again whatever it
    holds as its standard output.
  - A Modal-built image drops the sticky bit: in a grading container `/tmp`, `/var/tmp` and
    `/run/lock` are mode 777 (measured), so any account may rename any entry there, root's
    folders included. A grader sets them to 1777 at its start and checks that they are, makes its
    own work folders under a parent only root can write, and reaches a file the measured code
    could have touched through a descriptor or without following links. The same three folders
    are cleared of what the account owns between steps, and a world-writable file of the image
    (Modal's own `/__modal/deps/.lock` is one) is closed to other accounts at the start.
  - Kernel-held stores (System V objects, POSIX message queues, kernel keys) cannot be removed
    reliably in a grading container, so the calls that make them are refused by a filter
    (`KERNEL_STORE_CALLS` in manifold-representation's `tests/evaluator/runner.py`).
  - The account's processes are killed before anything is tested, whatever a listing says, and
    "nothing is left" is read with care: a process whose first thread has ended while another
    still runs is listed as a zombie. Measured in a grading container on Modal, its status says
    `State: Z`, `VmRSS: 0 kB` and `Threads: 2`, and `ps -L` prints nothing for it. Its
    `/proc/<pid>/task` folder was missing in one container and present in another, so a test
    reads it when it is there and does not rely on it. So a test for leftovers counts a zombie whose status has more than one
    thread as running. Seeing one is no fault of the code, though: an ordinary program with
    several threads is listed that way for a moment whenever it ends (in 77 of 80 runs of a
    program with eight working threads, for up to 0.1 s, and longer on a loaded host), so a
    grade is never made invalid for it. A memory figure summed from `VmRSS` reads 0 for such a
    process, and counts it by reading the status of one of its threads that still runs, under
    the thread's own number: `/proc/<thread>/status` is readable though no listing shows it, its
    `Tgid` is the process and its `VmRSS` the whole process's (hutter-prize-compression's `tests/measure.sh`).
    The search for such a thread covers every number up to `pid_max`, in passes with a time
    budget that resume where they stopped: a search over a window after the process's own number
    can be dodged by a program that starts threads until one falls outside it. A process whose
    memory cannot be read is never counted as 0.
  - A kill sent as the account itself, to everything it may signal, reaches all of its processes
    in one call, which no process can fork its way out of. But the sender is the account's own
    while it sends, so a process left running can stop it: in a grading container a sender that
    was waited for without a limit was still stopped five seconds later in 5 of 5 tries, and
    the grade would have hung there until its timeout. So the sender is waited for a second at
    most and then killed by root, and when its kill did not go out root kills each listed
    process of the account itself (`stop_account` in cherimoya-triton-training's `tests/benchmark/measure.py`).
    The sender takes the account's identity only right before its kill, in a process that root
    started: `subprocess` with `user=` or `group=` changes the ids in the child before its
    exec and waits for that exec without any limit, so a sender started that way can be
    stopped before it runs and hold the grade whatever the timeout says (measured: a stop of
    that kind had not ended after 35 minutes). A `setpriv` prefix, or a child that calls
    `setuid` itself after root has started it, is waited for within the timeout.
    A killed process is given tens of seconds to be gone, and one that outlasts them is a
    fault of the grade and not of the code.
- **A grade leaves the agent room to work.** A few minutes where it can be. A grade that can run
  long has a limit, and the instruction says how long a grade takes.
- **The grading is transparent.** The agent gets the measuring code and can measure itself. Only
  held-out data is held back.

## The README of a task

- Every task's own README.md (for maintainers) says what the task is, how it is laid out, how a
  grade runs and why it is set up that way, and gives its reference numbers: what the solution and
  the starting point measure through the real grader, on the grading machine.
- Every number in it was measured, and it says on what. A number that a change has made stale is
  measured again or taken out.

## Text

- Applies to instruction.md, every README and every other document the agent or a maintainer reads, and
  to the text values in task.toml. Code and code comments follow the house style.
- ASCII only. No em dashes and no en dashes. No semicolons. Plain sentences.
- The mechanics of submitting and of ending the run are in the instruction's templated ending. The
  task's own paragraphs say what is graded and where, never how `submit` works.

## No meta-comments

Nothing in a task folder (instruction, READMEs, documents, task.toml values and comments, Dockerfiles,
code comments and docstrings, tool help) says how the task was built, ported or changed, or where it came
from: no earlier versions of the bench or the task, no source repositories or commits as provenance, no
"the port", "the source task", "unchanged from", "the builder". No mention of the team or company behind
the task, of any person, or of dates when something was built or measured. Kept: what the task is and how it works,
measured numbers (without dates), licence attributions and upstream credits a licence requires, and URLs
or dataset and model names a build fetches. Build history lives outside the task folders.

## The instruction

instruction.md is plain text, never markdown: no title, no headings, no labels standing in for headings
("Setup:"), no lists, no emphasis, no code fences, no tables. Commands and paths may be inline code in
paired backticks. It reads as a person handing the work to a capable colleague, in plain paragraphs (one
paragraph per line, no hard wrapping). An equation may be written in LaTeX, and a command or a formula that
has to be exact may stand on a line of its own.

It says what we want and why, what is in `/app`, which folder is sent, how a grade runs and what it
shows, and what makes a grade invalid. A library task frames the work as building out the library. What
the agent must know to do the work and to be graded fairly is stated exactly, every threshold and limit
included, and the details are in the files it points to.

The grading is transparent. The agent can see how it is graded and measure itself: the grader's measuring
code is in `/app`, and the only thing held back is held-out data.

The templated ending closes it, the same in every task but for what task.toml fills in:
tools/templates/submitting.md, then tools/templates/ending.md with the time and the machine. tools/ending.py --write renders
it into the instruction and check.py checks it is there word for word, so change the template and render
it again, never the ending in one task.

No lab notebook and no research loop: the agent's transcript, its commits and the notes it gives each
submission are the record, and the instruction never says how to run experiments. No research coaching
either.

The time is said once, in the ending, as "You have 12 hours for this." arx rewrites the phrase "You have
12 hours" for a run with another budget, so it is written exactly like that.

## QA

1. `python3 tools/check.py`: structure, settings, the grader's copies and pins, and the text rules.
2. A read-only review: what the agent is told against what is graded, the images, the grader, and what
   the agent is shown.
3. The solution and the starting point graded through the real grader on the grading machine, and
   for every way a grade could be gamed, an attempt at it graded and shown to gain nothing.
   `tools/grade_on_modal.py` grades any folder with a task's grading image, settings and CPU pin,
   as many times as asked, without a judge or a box. It can also grade a run's submissions again
   for analysis. A run's result is the grade made during the run, and a timed score moves from host
   to host by as much as each timed task's README says.
4. The oracle run through arx. arx runs the oracle only on an EC2 box
   (`arx run <task> --box new --agent oracle`), whose CPU can differ from a Modal run's, so its
   times are not the agent's.
