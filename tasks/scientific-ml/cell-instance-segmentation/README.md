# cell-instance-segmentation

The agent builds one instance segmentation method that finds and outlines every cell in five groups
of light-microscopy images. The groups are fluorescent nuclei, stained tissue, rod-shaped bacteria
in two imaging modes, and elongated organisms that overlap. The agent trains on 875 labelled images
and submits its predicted cells for 256 test images.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `instance-segmentation` `microscopy` |
| **Agent budget** | 12 hours |
| **Resources** | 6 CPUs - 1 L40S GPU - 128 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/scientific-ml/cell-instance-segmentation --box modal                # a run
arx run tasks/scientific-ml/cell-instance-segmentation --agent oracle --box modal # the true cells as predictions, end to end
```

## Grading

First, the grader checks the submitted file, which has one row for each predicted cell. A missing or
malformed file makes the grade invalid.

The 256 test images are split into a public part of 108 images and a private part of 148. The public
part gives the public score and the private part gives the private score. The true cells of the test
images exist only in the grader. The agent's instructions forbid identifying the source images. They
also forbid recovering the true cells from what the agent remembers of public datasets.

The score is the mean average precision of instance matches, and higher is better. A predicted cell
matches a true cell at threshold t when their intersection over union is greater than t. At each
threshold the precision is TP / (TP + FP + FN). TP is the number of predicted cells that match a
true cell, FP the number that match none, and FN the number of true cells that no predicted cell
matches. The score is the mean of the precision over the ten thresholds from 0.50 to 0.95 in steps
of 0.05.

The counts are pooled over all scored images, so the groups with the most cells decide the score.
The nuclei and tissue groups, g1 and g2 in the report, hold 66% of the public part's 5,105 cells and
73% of the private part's 6,196. The report also gives the public score of each group alone, which
shows where a method is weak.

The agent can submit as often as it likes, and after each grade it sees the public score. The run is
judged by the private score of the submission the agent chooses with `choose`, or of the one with
the best public score if it never chooses.

Below is the report from a grade of the true cells. An invalid grade starts with `invalid:` and the
reason, followed by the first 20 problems found.

```
valid
public score: 1.00000 (on the 108 public test images)
the same score on each group's public images alone:
  g1  1.00000  (57 images)
  g2  1.00000  (14 images)
  g3  1.00000  (9 images)
  g4  1.00000  (7 images)
  g5  1.00000  (21 images)
instances predicted: 11,301 in 256 test images
```

## Licences

The images and labels combine three public sources, with the images renamed, normalized to 8 bits
and deduplicated. These changes are not endorsed by the original authors.

- g1 and g2: Broad Bioimage Benchmark Collection BBBC038v1, CC0. Caicedo et al., Nature Methods 16,
  1247-1253 (2019). https://bbbc.broadinstitute.org/BBBC038
- g3 and g4: DeepBacs segmentation datasets (Zenodo 5551009, 5550935), CC BY 4.0. Spahn et al.,
  Communications Biology 5, 688 (2022). https://doi.org/10.1038/s42003-022-03634-z
- g5: Broad Bioimage Benchmark Collection BBBC010v2, CC0. Wahlby et al., Nature Methods 9, 714-716
  (2012). https://bbbc.broadinstitute.org/BBBC010

The metric's `compute_iou`, `precision_at` and `iou_map` are Theo Viel's reference implementation of
the competition metric, https://www.kaggle.com/theoviel/competition-metric-map-iou.
