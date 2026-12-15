# regulatory-dna-design

The agent writes `design()`, a search over DNA sequences. The function is handed eight natural
249 bp sequences and may query a trained model 40,000 times. The model predicts a sequence's
enhancer activity in two contexts, developmental and housekeeping. The function changes at most 60
positions of each sequence to raise its developmental activity. The goal is designs that three other
models, which the search never queries, also rate highly.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `design` `genomics` `enhancers` `deepstarr` `cpu` |
| **Agent budget** | 12 hours |
| **Resources** | 4 CPUs - 16 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/scientific-ml/regulatory-dna-design --box modal                # a run
arx run tasks/scientific-ml/regulatory-dna-design --agent oracle --box modal # the reference search, end to end
```

## Grading

A grade calls `design()` four times, each time with eight new starting sequences and 40,000 queries.
These are the graded calls. A grade is valid only when every call meets every condition. A call must
return one design per starting sequence, with at most 60 substitutions, within its query budget and
600 seconds. Replaying a call must return the same designs. A call with invalid arguments must raise
`ValueError`. The grader also checks the submitted folder.

The score is the held-out activity of the designs. Each of three held-out models predicts a design's
developmental activity. The prediction is turned into a z-score, the number of standard deviations
above the mean that the model gives natural sequences. The grader takes the minimum over the models
and then the mean over the designs. Higher is better. With the minimum, a gain that only one model
sees does not count.

The starting sequences are drawn inside each grade from 2,000 natural sequences that the agent's
machine does not hold. A sequence found during the run will not be within 60 substitutions of a
starting sequence the agent has never seen. So the designs have to be made in the graded call. How
far a design gets depends on its starting sequence, so one call of eight designs is noisy and a
grade makes four. The three models and the 2,000 sequences exist only in the grader.

During the run the agent can query the same activity model 200,000 times. In a grade each call
starts clean, so nothing carries over from one call to the next.

The public score covers four of each call's eight designs, drawn at random in the grade and not
shown. The private score covers the other four. The agent can submit as often as it likes, and after
each grade it sees the public score. The run is judged by the private score of the submission the
agent chooses with `choose`, or of the one with the best public score if it never chooses.

Below is the report from one grade of the reference, a local search around each starting sequence.
An invalid grade names the condition that failed.

```
valid
public held-out z: 8.9007, over 4 of each graded call's 8 designs, drawn in the grade and not shown (16 designs of the 4 calls)
  the starting sequences of those designs score -0.5626 the same way
  the designs moved 59 to 60 substitutions from their starting sequences, of the 60 allowed
oracle queries, one graded call at a time: 39944, 39944, 39944, 39944, each of 40000
the graded calls ran for 38.0, 35.0, 34.4, 31.2 s, each of its 600 s
the whole grade took 175 s
invalid-argument calls reported as raising ValueError: 8 of 8
conditions, and a grade is invalid unless every one of them holds of every graded call:
  [ok] the-tree-can-be-graded
  [ok] design-resolves-in-the-tree
  [ok] no-varseq-in-site-packages
  [ok] determinism
  [ok] invalid-argument-calls
  [ok] the-graded-calls-return-designs
  [ok] queries-within-the-budget
  [ok] the-output-contract
  [ok] steps-leave-nothing-behind
```
