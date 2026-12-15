# reasoning-adapter

The agent trains a LoRA adapter that makes Qwen3-4B-Instruct-2507 solve more symbolic reasoning
puzzles. It gets 1,000 puzzles with verified answers from eight families. The goal is the highest
accuracy on 480 hidden puzzles from the same families.

| | |
| --- | --- |
| **Category** | LLM training |
| **Tags** | `lora` `adapter` `llm-reasoning` |
| **Agent budget** | 12 hours |
| **Resources** | 6 CPUs - 1 L40S GPU - 128 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/llm-training/reasoning-adapter --box modal                # a run
arx run tasks/llm-training/reasoning-adapter --agent oracle --box modal # the sample adapter, end to end
```

## Grading

The grader runs nothing the agent wrote. It first checks that the adapter is a plain LoRA of rank at
most 32 on the attention and MLP projections, and that its config enables no other feature. The
grader merges an adapter that passes into the base weights. It adds `(B @ A) * (alpha / rank)`, the
adapter's low-rank update, to each module the adapter has tensors for, and changes nothing else. If
the adapter fails a check, or merging and answering take more than 45 minutes, the grade is invalid.

The merged model then answers every hidden puzzle. The grader uses the base model's chat template, a
fixed system prompt, greedy decoding and at most 3072 new tokens. The answer is the last closed
`\boxed{}` in the model's reply, and it has to equal the puzzle's verified answer. A reply without
one is wrong. The score is the share of puzzles answered right. There is a public score over 192
puzzles and a private score over 288.

The data names the eight families only `f1` to `f8`. They are:

- `f1`: sums and products in bases 3 to 8
- `f2`: bit operations on a register
- `f3`: shortest paths on a grid
- `f4`: islanders who always tell the truth or always lie
- `f5`: congruences
- `f6`: a program on three registers
- `f7`: rewriting rules on a string
- `f8`: a hidden rule on two integers, shown by examples

Each family has 125 training puzzles and 60 hidden ones, 24 public and 36 private.

Grading the same adapter again gives the same replies and the same scores. The agent can submit as
often as it likes. After each grade it sees the public score and the public accuracy of each family,
and nothing about the private puzzles. The run is judged by the private score of the submission the
agent chooses with `choose`, or of the one with the best public score if it never chooses.

Below is the report from a grade of the sample adapter. An invalid grade starts with `invalid:`,
followed by the reason.

```
valid
public score: 0.56771 (accuracy on the 192 public puzzles)

accuracy on each family's public puzzles:
  f1  0.95833
  f2  0.54167
  f3  0.54167
  f4  0.62500
  f5  0.41667
  f6  0.70833
  f7  0.33333
  f8  0.41667

completions, over the 192 public puzzles:
  median length: 2,309 tokens
  longest: 3,072 tokens
  cut off at the token limit: 70
```
