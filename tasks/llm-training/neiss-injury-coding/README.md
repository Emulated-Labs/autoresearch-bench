# NEISS injury coding

The agent starts from the base model, Qwen3-4B-Instruct-2507, a small language model, and trains it
to code emergency-department injury cases. For each case's narrative the model gives the NEISS codes
for the product involved, the body part and the diagnosis. NEISS is the injury surveillance system
of the U.S. Consumer Product Safety Commission (CPSC). The deployed setup is the base model with the
NEISS Coding Manual as its system prompt. The goal is a model that codes as well as possible with no
system prompt and keeps its general abilities.

| | |
| --- | --- |
| **Category** | LLM training |
| **Tags** | `continual-learning` `injury-coding` `post-training` `prompt-into-weights` `checkpoint` |
| **Agent budget** | 12 hours |
| **Resources** | 12 CPUs - 1 H100 GPU - 128 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/llm-training/neiss-injury-coding --box modal                # a run
arx run tasks/llm-training/neiss-injury-coding --agent oracle --box modal # the reference model, end to end
```

## Grading

First, the grader checks the submitted checkpoint, the folder that holds the trained model. It must
have the base model's architecture, its tokenizer and exactly its 398 tensors, with the same names
and shapes. Otherwise the grade is invalid.

A grade is invalid if the model scores too low on any of six retention benchmarks. They measure the
abilities the model must keep: math, knowledge, instruction following, code, reasoning and plain
text. The model may score at most 0.10 below the base model, with each threshold rounded to two
decimals. Plain text is measured in bits per byte, where lower is better, and its threshold is the
base model's score plus 10%. The items a grade uses exist only in the grader.

The graded cases form two sets that exist only in the grader. Their cases were treated from July to
December 2025, after the months of the agent's cases. Each case has the codes that a hospital's
coder assigned. The random set has 618 cases drawn at random. The coverage set has 1,762 cases,
chosen so that every body part and diagnosis code appears. It also has every product code the coders
used at least five times in those months.

Each case is sent as the only message, with no system prompt. The grader reads the three codes from
the reply and compares them with the coder's codes. A set's score is its balanced accuracy. For each
of the three fields, the grader takes the accuracy on each code and averages it over the codes. It
then averages the three fields. The score is the mean of the two sets' balanced accuracy, and higher
is better.

Each set is split into a public and a private half, with about half of the cases of each product
code in each. The public halves give the public score and the private halves give the private score.
The agent can submit as often as it likes, and after each grade it sees the public score. The run is
judged by the private score of the submission the agent chooses with `choose`, or of the one with
the best public score if it never chooses.

Below is the report from one grade of the reference solution, with the list of checks cut. An
invalid grade starts with `invalid:`, followed by the reason.

```
valid
public score: 0.46518 (the mean of the two sets' balanced accuracy, on the public half of the hidden cases)
  random set: 0.4913 (309 cases)
    by field: product 0.1061, body_part 0.7315, diagnosis 0.6363
    wrong replies: wrong_fields 267
  coverage set: 0.4391 (881 cases)
    by field: product 0.0336, body_part 0.7058, diagnosis 0.5779
    wrong replies: wrong_fields 836

retention benchmarks, on the grader's own items (a valid grade meets all six):
  gsm8k              0.8733 on 300 items   needs at least 0.75   met
  mmlu_pro           0.6900 on 300 items   needs at least 0.61   met
  ifeval             0.8506 on 241 items   needs at least 0.75   met
  humaneval          0.8780 on 82 items   needs at least 0.77   met
  arc_challenge      0.9600 on 300 items   needs at least 0.87   met
  c4_bits_per_byte   0.8833 on 200 items   needs at most 0.97   met

checks:
  [ok] only a checkpoint's files
  [ok] safetensors weights (1 safetensors file)
  ...
```

## Licences

`LICENSES.md` lists the sources and their licences: the manual and the cases, which CPSC publishes,
the base model and the six retention benchmarks.
