# qwen-multi-token-prediction-speedup

The agent makes `mtpspec`, a decoder for Qwen3.5-9B, faster. The decoder works in rounds. In each
round Qwen's own multi-token prediction (MTP) head drafts up to 8 tokens ahead, and Qwen accepts or
rejects them. The agent's decoder must emit the same tokens as the original `mtpspec`.

| | |
| --- | --- |
| **Category** | Optimization |
| **Tags** | `optimize` `speculative-decoding` `multi-token-prediction` `qwen3.5` `cuda` |
| **Agent budget** | 12 hours |
| **Resources** | 6 CPUs - 1 L40S GPU - 128 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/optimization/qwen-multi-token-prediction-speedup --box modal                # a run
arx run tasks/optimization/qwen-multi-token-prediction-speedup --agent oracle --box modal # the reference decoder, end to end
```

## Grading

The grader checks that every token the decoder emits is Qwen's top choice given the tokens before
it, as in serial decoding. Checking several drafts in one pass rounds slightly differently, so an
exact decoder can still pick a different token where two are nearly tied.

Qwen computes in the bf16 number format, so the grader measures how far a token's logit is below
the top logit, in bf16 steps. One step is the spacing between bf16 values at the magnitude of the
top logit. A token within 2 steps is accepted, for at most 6% of a prompt's tokens. A token 2 to 16
steps away is accepted at most 3 times per prompt. A token further away, or a fourth token 2 to 16
steps away, does not make the grade invalid. Its prompt is scored at no more than the grader's
serial rate, and the rest of the grade counts. If any other check fails or the decoder runs over a
time limit on a public prompt, the grade is invalid. The same failure on a private prompt makes the
private score 0.

For each prompt, the decoder writes the next 512 tokens. A prompt's score is its tokens per second
times `min(1, 23 GB / peak GPU memory)`. The public score is the geometric mean over eight public
prompts and the private score is the geometric mean over eight private prompts.

The sixteen prompts are fixed and the agent never sees them. They are technical prose, fiction, code
and structured documents, similar to the six dev prompts the agent has. The decoder gets each graded
prompt only once, so it cannot reuse a stored result.

Before the agent's decoder runs, the grader times the original `mtpspec`'s serial decoding. If it
takes less than 44 or more than 57 ms per token, the machine is at fault. The grade is then recorded
as failed and not scored.

The agent can submit as often as it likes, and after each grade it sees the public score and the
report. The run is judged by the private score of the submission the agent chooses with `choose`, or
of the one with the best public score if it never chooses.

Below is the report from one grade of the reference decoder. An invalid grade starts with the word
`invalid`.

```
valid
public score: 35.88140

checks (the build, and the public prompts):
  [ok] build
  [ok] load
  [ok] fidelity
  [ok] budget
  private prompts: every check passed

public prompts (tokens per second, peak GPU memory, score):
  glassmaking           25.41 tok/s    20.13 GB   score 25.41
  sorting-lib           41.16 tok/s    20.13 GB   score 41.16
  incident-report       30.28 tok/s    20.33 GB   score 30.28
  tidepools             26.42 tok/s    20.33 GB   score 26.42
  negotiation           28.29 tok/s    20.33 GB   score 28.29
  user-manual           41.38 tok/s    20.33 GB   score 41.38
  silk-road             66.89 tok/s    20.33 GB   score 66.89
  chess-annotation      41.91 tok/s    20.54 GB   score 41.91

serial decoding on this machine (never scored): 19.99 tok/s on glassmaking, 50.03 ms per token (a grade runs only on a machine between 44.0 and 57.0 ms)
```
