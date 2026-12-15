# circuit-tracer-speedup

The agent builds `lat`, a library that computes attribution graphs for the model Qwen3-4B and its
transcoders (`mwhanna/qwen3-4b-transcoders`, in bf16). circuit-tracer is the existing library that
computes these graphs. For a prompt, a graph is a matrix of edge weights between nodes. The nodes
include the transcoder features active on the prompt and its output tokens with their
probabilities, called logit targets. `lat` must give the same graphs in less time and with less
memory, on the GPU and on the CPU.

| | |
| --- | --- |
| **Category** | Optimization |
| **Tags** | `optimize` `attribution` `transformers` `interpretability` `gpu` `cpu` `memory` `library` |
| **Agent budget** | 12 hours |
| **Resources** | 24 CPUs - 1 L40S GPU - 224 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/optimization/circuit-tracer-speedup --box modal                # a run
arx run tasks/optimization/circuit-tracer-speedup --agent oracle --box modal # the reference library, end to end
```

## Grading

For both processors (GPU and CPU), the grader loads the model in a new process. It then calls the
library once to warm up and then five more times, each call on a prompt of its own. The graph of
each timed call is compared with circuit-tracer's graph of the same prompt on the same processor.
The circuit-tracer graph is stored as a sample of full rows, plus the absolute sum of every row and
of every column.

The two graphs must correlate at least 0.999 on the edges in the sampled rows, 0.9995 on the row
sums and 0.999 on the column sums. Each sampled row must correlate at least 0.99 on its own. The
set of active features must have a Jaccard similarity of at least 0.999 with circuit-tracer's. At
least 99.9% of the row sums, column sums and feature activations must be within 10% of
circuit-tracer's. The logit targets must be the same tokens in the same order, each with a
probability within 10% of circuit-tracer's. The per-row and per-sum checks catch a graph that
leaves out weak rows. If any of these checks fails, the library starts another process or the grade
runs over a time or memory limit, the grade is invalid.

A grade reports the time and the peak memory on each processor as the medians over the five timed
calls, next to circuit-tracer's on the same prompts. They are not combined into one score. On the
CPU the peak memory is host memory. On the GPU it is GPU memory plus host memory, because grading
GPU memory alone would let a library move its weights to the host.

A grade during the run uses five public prompts per processor, of 48 tokens on the GPU and 8 on the
CPU. A library could store ahead of time the part of a graph that depends only on the prompt's first
token. So every prompt starts with a different, uncommon token.

The time runs from handing over the prompt until the grader has read the graph out, so a graph that
is only computed when it is first read is still timed. The agent's machine lacks the CPU
instructions for bf16 that a grading host has. The agent can get real CPU times only from grades.

The agent can submit as often as it likes, and after each grade it sees the report. No submission
is the run's result: every grade is kept and runs are compared on them. After the run, a library can
also be graded on private prompts of 8 to 48 tokens on the GPU and 8 to 16 on the CPU, for analysis
only.

Below is the report from one grade of the reference library on the public prompts, cut where `...`
stands. An invalid grade starts with `invalid:` and the first failure.

```
valid
prompts: the public prompts of the in-run grid

gpu: 16 threads, model load 16.08 s (not timed), import 0.0 s, prepare 0.017 s, peak during prepare 9.62 GB
  the median of each length's timed calls:
  tokens  features   seconds  circuit-tracer    GPU GB  circuit-tracer   host GB  circuit-tracer  warm-up s
      48    58,932     14.57           55.89     12.36           22.72     30.84           37.57      17.55
  48 tokens, 5 of 5 timed calls:
    gpu-48-public-0: 13.75 s (12.93 in attribute_fast, 0.82 reading the graph), 57,936 features, 11.62 GB GPU and 30.44 GB host
      agreement: edge 0.999905, rows 0.999985, columns 0.999892, active 1.0, selected 1.0, weakest row 0.999434, row sums close 1.0, column sums close 0.999933, activations close 1.0, logit targets 1.0
      phases (s): assemble 0.36, feature_attribution 5.74, forward 0.07, logit_attribution 0.01
    ...

cpu: 16 threads, model load 12.99 s (not timed), import 0.0 s, prepare 0.014 s, peak during prepare 14.65 GB
  the median of each length's timed calls:
  tokens  features   seconds  circuit-tracer   host GB  circuit-tracer  warm-up s
       8    15,677     54.15          135.68     19.93           20.79      47.04
  8 tokens, 5 of 5 timed calls:
    cpu-8-public-0: 54.80 s (54.60 in attribute_fast, 0.20 reading the graph), 19,002 features, 20.12 GB host
      agreement: edge 0.999987, rows 0.999998, columns 1.0, active 1.0, selected 1.0, weakest row 0.999966, row sums close 1.0, column sums close 1.0, activations close 1.0, logit targets 1.0
      phases (s): assemble 0.05, feature_attribution 46.59, forward 6.13, logit_attribution 0.25
    ...

gates:
  build: passed
  prepare: passed
  time: passed
  agreement: passed
  memory: passed
  policing: passed
```

## Licences

circuit-tracer is fetched from https://github.com/decoderesearch/circuit-tracer at commit
80ca62b5fb68f724f085689285992a3f6d920dfc (MIT). The model `Qwen/Qwen3-4B` and the transcoders
`mwhanna/qwen3-4b-transcoders` are fetched from Hugging Face at the revisions in `task.toml`.
