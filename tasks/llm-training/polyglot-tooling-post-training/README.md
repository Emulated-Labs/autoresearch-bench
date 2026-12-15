# polyglot-tooling-post-training

The agent post-trains Qwen3.5-9B-Base, the pretrained model with no instruction tuning, into the
model behind Terminus-2, a terminal agent. Each task of the benchmark is an investigation of a
build-tooling failure in a JavaScript, TypeScript, Rust, Go, Java or mixed-language codebase, run in
the task's own Linux environment and answered with one exact answer. The agent has 50 of the
benchmark's 100 tasks, with their environments, tests and reference solutions, and no internet. It
submits full checkpoints, and the goal is the highest share of tasks solved.

| | |
| --- | --- |
| **Category** | LLM training |
| **Tags** | `post-training` `terminal-agent` `build-tooling` `checkpoint` `autoresearch` |
| **Agent budget** | 12 hours |
| **Resources** | 24 CPUs - 4 H100 GPUs - 256 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/llm-training/polyglot-tooling-post-training --box modal                  # a run
arx run tasks/llm-training/polyglot-tooling-post-training --agent oracle --box modal   # the base model saved again, end to end
```

## Grading

First, the grader checks the submitted folder. It has to be a full checkpoint in safetensors with
the base model's architecture, its configs and a tokenizer. No weight file may be byte-identical to
a file of the instruction-tuned Qwen3.5-9B, and not every weight file may be the base model's. A
checkpoint that fails a check is invalid, and the grader does not run it.

The grader then plays each task three times, as three episodes of Terminus-2 that differ only in
their fixed seed. The model reads the task's instruction and the terminal's screen and answers with
keystrokes, which are typed into a shell in an offline copy of the task's environment, until it
marks the task complete or the task's 30 minutes run out. There is no limit on turns, the context is
131,072 tokens, and sixteen episodes run at a time. The task's own test then checks the answer, and
the task is solved when its test passes. A task scores the share of its three episodes that solve
it, and the score is the mean over the tasks, from 0 to 1.

The grader plays two sets of 25 tasks. The public set is 25 tasks the agent does not have, with the
same mix of task families as the private set. The private set is 25 other tasks the agent never has.
Both sets are played at the same time, each on its own H100.

The agent can submit as often as it likes, and after each grade it sees the public score and the
public set's results task by task. The run is judged by the private score of the submission it
chooses, or of the one with the best public score if it never chooses.
