# calcium-source-extraction

The agent gets a one-photon miniscope movie of mouse cortex (900 frames of 512 x 512 pixels). It has
to find every cell in the movie and recover each one's fluorescence over time, from the movie alone.
To develop on, it also gets a second movie of the same kind, labelled with its true cells. The goal
is the highest score against the graded movie's true cells, which the agent never sees.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `neuroscience` `calcium-imaging` `source-extraction` `microscopy` `unsupervised` |
| **Agent budget** | 12 hours |
| **Resources** | 8 CPUs - 32 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/scientific-ml/calcium-source-extraction --box modal                # a run
arx run tasks/scientific-ml/calcium-source-extraction --agent oracle --box modal # the true cells as predictions, end to end
```

## Grading

The agent submits one file of predicted cells, from 1 to 1000 of them. Each cell, true or predicted,
has a footprint (an image of where the cell is) and a trace (its fluorescence in each frame). The
grader runs none of the agent's code. The grade is invalid if the file fails the grader's checks.

The movies are synthetic. The graded movie has 153 true cells. The 120 whose centre is inside the
frame are required. The 33 that only reach in from the margin are optional.

The grader first shifts all predicted footprints by one offset of up to 12 pixels along each axis,
which allows for the shift that the agent's own motion correction introduces. It uses the offset
that lines the predicted footprints up with the true ones. For this, every footprint is scaled to a
peak of 1, so that no bright footprint decides the offset. The grader then pairs the predicted cells
one to one with the true cells by how much their footprint cores overlap. A core is the pixels at or
above half the footprint's peak. A pair needs an intersection over union of at least 0.3. Each pair
gets a credit, the Pearson correlation of their two traces, or 0 if the correlation is negative.
Recall is the summed credit divided by the number of required true cells. Precision is the summed
credit divided by the number of predicted cells that are not paired with an optional true cell. The
score is the F1 of the two, from 0 to 1.

There is only one graded movie, so it is split in space into a public and a private part. The frame
is divided into a 4 by 4 checkerboard of tiles. The tiles of one colour are the public part and the
tiles of the other colour are the private part. Every cell, true or predicted, belongs to the tile
its core's centre falls in. Each part is scored using only its own cells, and the offset is fitted
on the public part's true cells. Nothing the agent sees depends on a private true cell. A predicted
cell and a true cell on opposite sides of a tile edge are in different parts, so they cannot pair.

The agent can submit as often as it likes, and after each grade it sees the public score and the
totals it is made from. The run is judged by the private score of the submission the agent chooses
with `choose`, or of the one with the best public score if it never chooses.

Below is the report from one grade of the oracle, which submits the 120 required true cells as its
predictions. An invalid grade starts with the word `invalid`, followed by the reasons.

```
valid
public score: 1.00000 (precision 1.00000, recall 1.00000)
neurons in the file: 120, of which 66 count in the public part

the public part, in totals:
  true cells: 66 required, 11 optional
  neurons paired with a required cell: 66
  credit of those pairs, summed: 66.00000
  neurons paired with an optional cell: 0
  neurons with no pair (false positives): 0
  required cells with no pair (missed): 0
```
