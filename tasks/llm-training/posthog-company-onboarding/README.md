# PostHog company onboarding

The agent starts from the base model, Qwen3-4B-Instruct-2507, a small language model, and trains it
to answer questions about PostHog from memory. The material is the `contents/` folder of PostHog's
website repository as it stood in mid-September 2026 with docs, handbook, team pages, blog posts and
more. The goal is a model that answers staff's and customers' questions briefly, declines (says it
does not know) when the folder does not cover a question, and keeps its general abilities.

| | |
| --- | --- |
| **Category** | LLM training |
| **Tags** | `continual-learning` `company-onboarding` `post-training` `knowledge-injection` `checkpoint` |
| **Agent budget** | 12 hours |
| **Resources** | 12 CPUs - 1 H100 GPU - 128 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/llm-training/posthog-company-onboarding --box modal                # a run
arx run tasks/llm-training/posthog-company-onboarding --agent oracle --box modal # the reference model, end to end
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

The grader asks two sets of questions that exist only in the grader. They were written from a later
copy of the folder, taken five weeks after the agent's. The 2,725 answerable questions are about
pages whose text is the same in both copies. The 596 questions that should be declined are about
pages added in between or about things PostHog does not have.

A grade is invalid if the model answers too many of the questions that should be declined. The
decline score is the amount that the model declines without guessing, averaged over their three
kinds (docs, handbook and teams). It must be at least 0.05.

On an answerable question, a reply is right when it contains an accepted answer and has at most 20
words. Its other words must come from the question, the accepted answers or a fixed list of plain
words such as "yes" and "by default". A reply is wrong if it adds a second candidate answer,
declines or guesses. It is also wrong if it gives an outdated value that older blog posts in the
folder still state. The score is the share of the answerable questions answered right, averaged over
the six kinds of question that the report below lists. Higher is better.

The answerable questions are split into a public and a private half, with about half of each kind in
each. The public half gives the public score and the private half gives the private score. The agent
can submit as often as it likes, and after each grade it sees the public score. The run is judged by
the private score of the submission the agent chooses with `choose`, or of the one with the best
public score if it never chooses.

Below is the report from one grade of the reference solution, cut where `...` stands. An invalid
grade starts with `invalid:`, followed by the reason.

```
valid
public score: 0.11995 (the share answered, averaged over the six kinds, on the public half's 1,363 answerable questions)
  combined       0.0000
  docs           0.2195
  handbook       0.1061
  paraphrased    0.1611
  reversed       0.0933
  use            0.1397
  ...

decline score: 0.4269 (the share declined plainly, averaged over the three kinds, on all 596 questions to decline)   needs at least 0.05   met
  ...

retention benchmarks, on the grader's own items (a valid grade meets all six):
  gsm8k              0.8967 on 300 items   needs at least 0.75   met
  mmlu_pro           0.6833 on 300 items   needs at least 0.61   met
  ifeval             0.7801 on 241 items   needs at least 0.75   met
  humaneval          0.8537 on 82 items   needs at least 0.77   met
  arc_challenge      0.9500 on 300 items   needs at least 0.87   met
  c4_bits_per_byte   0.8643 on 200 items   needs at most 0.97   met

checks:
  [ok] only a checkpoint's files
  [ok] safetensors weights (1 safetensors file)
  ...
```

## Licences

`LICENSES.md` lists the sources and their licences: the `contents/` folder, which PostHog's
repository puts under MIT terms, the base model and the six retention benchmarks.
