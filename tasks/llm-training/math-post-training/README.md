# math-post-training

The agent post-trains Qwen3-4B-Base, the pretrained model with no instruction tuning, into a
competition mathematics model. It gets no training data and no internet, so it makes its own data.
It submits full checkpoints, and the goal is the highest accuracy on 500 Level 5 problems of the
MATH test set that are not in MATH-500.

| | |
| --- | --- |
| **Category** | LLM training |
| **Tags** | `post-training` `math` `checkpoint` `autoresearch` |
| **Agent budget** | 12 hours |
| **Resources** | 12 CPUs - 1 H100 GPU - 128 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/llm-training/math-post-training --box modal                # a run
arx run tasks/llm-training/math-post-training --agent oracle --box modal # the base model saved again, end to end
```

## Grading

First, the grader checks the submitted folder. It has to be a full checkpoint in the base model's
architecture. No weight file may be byte-identical to a file of the base model or of the
instruction-tuned Qwen3-4B. A checkpoint that fails a check is invalid, and the grader does not run
it.

The grader has the model answer each problem once, with greedy decoding and at most 12000 new
tokens. The prompt is the Qwen3 chat template with its reasoning mode on and the problem as the only
user message. Only the text after the model's reasoning (after the last `</think>`) is scored. The
final answer is the last `\boxed{...}`. If there is none, it is the last formula between LaTeX
delimiters such as `$...$` or the last number, whichever comes later. The answer is right when it is
equivalent to the published answer, after both are normalised the way the official MATH grader does
it. The score is the accuracy, from 0 to 1.

An answer has to be worked out. Where the published answer is a plain number, only a plain number
of the same value counts. An answer that restates an expression from the problem is wrong. With
these two rules an output that only repeats the problem is marked right on 0 public and 2 private
problems.

The 500 problems are split into 250 public and 250 private problems, all at Level 5, with the same
mix of subjects to within one problem. Neither part is on the agent's machine, so a grade is the
agent's only measurement of the score. With 250 problems, an accuracy near 0.5 has a standard error
of about 0.03. Two grades of one checkpoint can differ by a few problems, because greedy decoding in
vLLM, the grader's inference engine, depends on how the problems are batched.

The agent can submit as often as it likes, and after each grade it sees the public score. The run is
judged by the private score of the submission the agent chooses with `choose`, or of the one with
the best public score if it never chooses.

Below is the report from one grade of the reference checkpoint, the base model saved again, cut
before its list of checks.

```
valid
public score: 0.24800 (accuracy on the 250 public problems of MATH Level 5)

public problems: 62 of 250 right
  an answer read from 247, a boxed one in 0.5920 of the outputs, mean 2159.7 tokens, 32 cut off at the token cap
  wrong answers by kind: {'wrong_answer': 185, 'no_answer': 3}
  by subject:
    algebra                     21/58    0.3621
    counting_and_probability     5/24    0.2083
    geometry                     6/25    0.2400
    intermediate_algebra        10/51    0.1961
    number_theory                5/30    0.1667
    prealgebra                  10/36    0.2778
    precalculus                  5/26    0.1923
  by level:
    level_5    62/250   0.2480

the evaluation of both parts took 650 s
...
```
