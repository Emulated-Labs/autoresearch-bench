# The sets

`dev_1` and `dev_2` are two sets. A set is nine suites, and a suite is one kind of data: a number
of latent objects, training rows to fit on, and evaluation rows to transform. The two sets have
different objects and rows. The two graded sets are made the same way, with objects and rows of
their own, and are not on this machine.

Each object is a low-dimensional shape (a curve, a surface, or a cloud of real network
activations) that lives in a subspace of its own of a few dimensions. A row is the sum of the
objects active in it, each at its own point of its shape and with its own amplitude, plus noise.
Only a few objects are active in a row. Some rows have none, and some have exactly one.

| Suite | Dimension | Training rows | What it varies |
|---|---|---|---|
| `core_balanced` | 36 | 1,900 | the plain case |
| `neural_hybrid` | 48 | 2,300 | four of the objects are clouds of network activations |
| `extended_topologies` | 64 | 2,900 | more kinds of shape, most of them curved |
| `correlated_supports` | 48 | 2,500 | objects that tend to appear together |
| `coherent_subspaces` | 44 | 2,500 | objects whose subspaces overlap |
| `long_tail` | 48 | 2,700 | objects that are rare in the training rows and not in the evaluation rows |
| `noisy_amplitudes` | 56 | 2,800 | heavy noise, and amplitudes that vary widely and change sign |
| `support_shift` | 50 | 2,700 | evaluation rows with about twice as many objects as training rows |
| `scaled_mixture` | 72 | 3,500 | the largest: the most dimensions and rows |

A suite has the same dimension and the same numbers of rows in every set. Its number of objects
does not: it is drawn for each set, up to 3 fewer or 3 more than the suite's usual number, and
across the suites it runs from 9 to 27. So the number of objects cannot be read off the shape of
the data.

The clouds of network activations are four-dimensional charts of the activations of a language
model and of vision models. The dev sets use four of them, and the graded sets use four others,
from other layers, views and models, so the graded clouds are not ones the dev sets show. They
are derived from two public datasets under CC-BY-4.0:
`scaleinvariant/llama-3.2-1b-instruct-lmsys-chat-1m-activations` and `mpg-ranch/drone-lsr`.

## A suite's folder

| File | Array | Shape | What it holds |
|---|---|---|---|
| `config.json` | | | what `fit` and `transform` are handed: `schema_version`, `ambient_dim` (d), `max_features` (48, the most objects `fit` may learn), `train_rows` (n) and `predictions_file` (`predictions.npz`) |
| `train.npz` | `x` | (n, d) float32 | the rows `fit` is given |
| `match.npz` | `x` | (420 to 680, d) float32 | evaluation rows, used to pair a program's objects with the true ones |
| `score.npz` | `x` | (720 to 1,020, d) float32 | evaluation rows, the ones that are scored |
| `truth.npz` | `match_active`, `score_active` | (rows, M) bool | which of the M true objects are active in each evaluation row |
| | `match_contributions`, `score_contributions` | (rows, M, d) float32 | what each true object adds to each evaluation row (zero where it is not active) |
| | `match_pair_id`, `score_pair_id` | (rows,) int32 | two rows with the same id differ in one object only, and -1 is a row in no such pair |
| | `match_changed_factor`, `score_changed_factor` | (rows,) int32 | the object that differs in a row's pair, or -1 |
| | `permutation` | (score rows,) int64 | the order of the scoring rows in the `transform` call that gets them in another order |
| | `mixing_order` | (match rows + score rows,) int64 | the order of the matching rows followed by the scoring rows, as one array, in the `transform` call that gets them mixed |

There is no truth for the training rows. `permutation` and `mixing_order` are the two orders a
suite's outputs are checked with, and they are a set's own, so the checks run here as they do in
a grade. In a grade a program is handed `train.npz` and `config.json` when it fits and rows when
it transforms, and can read nothing else of a set.
