# manifold-representation

The agent writes a representation-learning program from scratch. The data is high-dimensional
observations, called rows. Each row is the sum of a few hidden objects plus noise. An object is a
curve, a surface or a cloud of activations from real neural networks. The program has two commands.
`fit` learns up to 48 objects from training rows. `transform` splits new rows into each object's
contribution. The goal is to recover every true object's contribution.

| | |
| --- | --- |
| **Category** | Scientific ML |
| **Tags** | `scientific-ml` `representation-learning` `dictionary-learning` `cpu` |
| **Agent budget** | 12 hours |
| **Resources** | 4 CPUs - 16 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/scientific-ml/manifold-representation --box modal                # a run
arx run tasks/scientific-ml/manifold-representation --agent oracle --box modal # the reference program, end to end
```

## Grading

The grader first checks the submitted folder. The program may not import a library that does the
modelling for it, such as scikit-learn or a dictionary-learning package.

A grade then runs the program on a public set and a private set. Each set holds the same nine suites
with new objects and rows. A suite is a dataset made with its own generator settings, such as the
dimension and the number of rows. For each suite `fit` runs on the training rows and may take 100
seconds. `transform` then runs on the evaluation rows four times, in different orders and batches.
Three of the calls may take 20 seconds each. The call that mixes the scoring rows among the matching
rows is a larger batch and gets proportionally more time. For each row, `transform` writes each
object's contribution and a bias.

A suite is invalid when a command fails, runs over its time limit or writes output in the wrong
format. It is also invalid when the contributions plus the bias differ from the reconstruction by
more than 0.001 of the size of the data. The outputs for a row must also stay the same, to within
0.001 of their size, when the rows are reordered or mixed with other rows. A grade is valid only
when all eighteen suites are.

The grader pairs the learned objects one to one with the true objects on one part of the evaluation
rows and scores the other part. There each true object gets an R^2, which compares its contribution
with that of the learned object paired with it. A negative R^2 counts as 0. A suite's recovery is
the sum of these divided by max(M, G), for M true objects and G learned ones. Dividing by the larger
number stops a program from writing every object in several versions and letting the pairing choose.
The score of a set is the mean recovery of its nine suites. It runs from 0 to 1, and higher is
better.

Each suite has a base number of objects. Each set adds or subtracts up to 3 from it at random, so a
program has to find the number from the data. The agent has two sets that come with the true
contributions. It does not have the generator that makes the sets. The graded sets take their
activation clouds from other layers and models than the agent's sets do.

Each command starts clean, so `transform` cannot carry answers from one call to the next. The tool
`quick` lets the agent run three of the public suites on the grading machine. It is not a grade.

The agent can submit as often as it likes, and after each grade it sees the public score and a
report on the public set. The run is judged by the private score of the submission the agent chooses
with `choose`, or of the one with the best public score if it never chooses.

Below is the report from one grade of the reference program, a sparse additive union-of-subspaces
learner. `objects` is the number the program learned.

```
valid

the public set:
  score: 0.34559 (the mean recovery of 9 suites)

    suite                  recovery  objects  discovery AP  reconstruction R2  active per row   fit s  transform s  mixed s
    coherent_subspaces       0.3781       27        0.7843             0.9644            6.57     5.4          1.4      1.4
    core_balanced            0.3582       17        0.6488             0.9630            3.19     4.0          1.6      1.3
    correlated_supports      0.5366       22        0.7196             0.9523            2.95     5.1          1.4      1.5
    extended_topologies      0.7192       27        0.8755             0.9604            4.26     6.2          1.5      1.4
    long_tail                0.2047       48        0.6152             0.9091            5.59     5.1          1.4      1.4
    neural_hybrid            0.1050       48        0.5129             0.9335            5.82     4.9          1.3      1.3
    noisy_amplitudes         0.2270       48        0.6742             0.9195           16.05     5.8          1.4      1.5
    scaled_mixture           0.3892       46        0.7654             0.9391            6.13     7.5          1.3      1.3
    support_shift            0.1921       48        0.5508             0.9278            5.62     5.8          1.3      1.3
```
