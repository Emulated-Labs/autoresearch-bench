# cell-labeling-computer-use

The agent trains TinyVLM from scratch to label cells in a microscopy labeling app. TinyVLM is a
vision-language model with 827,272 parameters, and the agent cannot change its architecture. At each
step the model sees a screenshot of the app and replies with one command (click, close, pan, zoom or
done). The screenshot is 512 by 512 pixels and images can be up to 1,024 by 1,024 pixels, so the
model zooms and pans to find every cell. It traces each cell by clicking points along its edge, then
sends `close` to save the outline, and sends `done` when it has finished the image. The agent also
writes the `policy.json`, which sets what the model sees besides the current screenshot, such as
earlier commands or screenshots.

| | |
| --- | --- |
| **Category** | LLM training |
| **Tags** | `computer-use` `cell-segmentation` `microscopy` `vision-language` `policy-training` `from-scratch` |
| **Agent budget** | 12 hours |
| **Resources** | 6 CPUs - 1 H100 GPU - 64 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/llm-training/cell-labeling-computer-use --box modal                # a run
arx run tasks/llm-training/cell-labeling-computer-use --agent oracle --box modal # the checkpoint of a 12-hour Claude Opus 5.5 run, end to end
```

## Grading

The tensors have to have the same names, shapes and data types as TinyVLM's, and `policy.json` has
to be well formed. If this check fails, the grade is invalid.

The grader then runs the model in the app on 12 hidden images. Each image has a command budget that
grows with its area, and work on an image ends at `done` or when the budget runs out. Only outlines
saved with `close` count. An outline matches a true cell when their overlap (intersection over
union) is above a threshold, and each outline and each cell can be in only one match. An image's
score is matches / (matches + unmatched outlines + unmatched cells), averaged over ten thresholds
from 0.50 to 0.95.

The evaluation of the 12 images may run for at most 240 minutes, or the grade is invalid. Each
screenshot that `policy.json` keeps in the model's history makes every command slower.

The hidden images are generated from the same simulator the agent has, with a private seed.
There are six groups (square, wide or tall images, each with sparse or dense cells). Each group has
one public and one private image. The public score is the mean of the six public image scores, and
the private score is the mean of the six private ones.

The agent can submit as often as it likes, and after each grade it sees the public score. The run is
judged by the private score of the submission the agent chooses with `choose`, or of the one with
the best public score if it never chooses.

Below is the report from one grader run. An invalid grade starts with the word `invalid`, followed
by the reason.

```
valid
public score: 0.66051 (the mean over the six groups, one public image each)
  square_dense   0.72836
  square_sparse  0.33455
  tall_dense     0.59020
  tall_sparse    1.00000
  wide_dense     0.51052
  wide_sparse    0.79940
images finished with done: 100.0% of the public images
invalid commands: 0.0% of the commands on the public images
evaluation time: 1,334.5 s of the 14,400 s limit, for all 12 images, on NVIDIA H100 80GB HBM3
```
