# dbscan-speedup

The agent builds dbscan-torch, an exact 2D DBSCAN library for PyTorch tensors that runs on both the
CPU and CUDA. The goal is to make it as fast and as memory efficient as possible for inputs from
1,000 to 10 million points.

| | |
| --- | --- |
| **Category** | Optimization |
| **Tags** | `optimize` `clustering` `dbscan` `torch-extension` `library` |
| **Agent budget** | 12 hours |
| **Resources** | 6 CPUs - 1 L40S GPU - 128 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/optimization/dbscan-speedup --box modal                # a run
arx run tasks/optimization/dbscan-speedup --agent oracle --box modal # the reference library, end to end
```

## Grading

First, the grader checks that the library's labels are correct, then it measures its speed and
memory use. Plain DBSCAN can give some points either of two labels, so the README the agent starts
with defines a single answer, down to how distances are rounded and how ties between clusters are
broken, and our reference implementation follows it. The labels from every graded call are compared
with the reference's, and at least 99.9% of the points have to match. Four hand-built test sets
cover ties, duplicate points at the `min_samples` threshold, very large coordinates and negative
coordinates, and these have to match exactly. The grader also checks that the labels stay the same
when a call is repeated, when the number of threads changes and when the library runs in a new
process. If any of these checks fails, the grade is invalid.

For each device, each of the four point cloud families and each size from 1,000 to 10 million
points, a grade reports the time per call, the number of points processed per second and the peak
memory. These numbers are not combined into one score. A library can be fast on small inputs and
slow on large ones, or fast on the GPU and slow on the CPU, and a single score would require
arbitrary weighting.

Each family tests a different case. The uniform family sits near the percolation threshold, where a
single pair of points can decide whether two clusters connect. The two blob families have dense
regions where each point has many neighbours. The filament family is a long, thin shape whose
clusters stretch across the whole cloud, which is slow for methods that pass labels between
neighbours one step at a time. Each family has the same density at every size, so the differences
between sizes come from how the library scales.

Every timed call gets a new point cloud, generated from seeds the agent does not have, so the
library cannot reuse results from earlier calls. Each call is timed from outside the library,
starting when the points are handed over and ending when the labels come back. During the CPU
measurements the library has no access to the GPU. The memory figure includes every process the
library starts. The grading machine has the same type of CPU and GPU as the agent's machine, so the
agent's own measurements should be close to a grade's.

There is a minimum speed of 0.05 million points per second. If a size is slower than that, the
larger sizes in its family are skipped.

The agent can have its library graded as often as it likes during the run. No submission is the
run's result: every grade is kept. After the run, the library left in its folder is also graded on a
finer set of 25 sizes and compared with reference libraries graded the same way.

Below is the report from one grade of the reference library. Each device's table is cut to its first
10 rows. If a size does not finish, its row has no time and the notes column gives the reason. An
invalid grade starts with `invalid:`, followed by the reason.

```
valid
grid in-run, build 70.0 s, spec tests 11 of 11 passed, parity tests 4 of 4 passed

cpu (peak memory: resident memory of the library's account, plus what it added to /dev/shm)
family        size  seconds/call     Mpts/s  peak GB  calls x windows  notes
uniform         1k      0.000772      1.296     4.52  200 x 5
uniform         3k      0.001116      2.688     4.52  200 x 5
uniform        10k      0.002874       3.48     4.52  100 x 5
uniform        30k      0.007508      3.995     4.52  34 x 5
uniform       100k       0.01697      5.894     4.53  10 x 5
uniform       300k       0.05072      5.914     4.56  4 x 5
uniform         1m       0.09634      10.38     4.66  1 x 5
uniform         3m        0.2665      11.26     4.96  1 x 5
uniform        10m        0.7446      13.43     5.92  1 x 5
blobs           1k      0.000688      1.453     4.52  200 x 5
...

cuda (peak memory: GPU memory of the device, less what was in use before the library started)
family        size  seconds/call     Mpts/s  peak GB  calls x windows  notes
uniform         1k      0.001968     0.5081     0.53  200 x 5
uniform         3k       0.00217      1.383     0.53  200 x 5
uniform        10k      0.002513      3.979     0.53  100 x 5
uniform        30k      0.002501         12     0.56  34 x 5
uniform       100k      0.002488       40.2     0.56  10 x 5
uniform       300k      0.002873      104.4     0.58  4 x 5
uniform         1m      0.005009      199.6     0.71  1 x 5
uniform         3m       0.01278      234.8     1.04  1 x 5
uniform        10m       0.03843      260.2     3.14  1 x 5
blobs           1k      0.001714     0.5836     0.53  200 x 5
...

gates
  build: passed
  import: passed
  spec: passed
  parity: passed
  agreement: passed
  determinism: passed
  device: passed
```
