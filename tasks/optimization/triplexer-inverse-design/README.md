# triplexer-inverse-design

The agent designs the silicon layout of a triplexer on 220 nm silicon-on-insulator, for the optical
network unit at the end of a fibre-to-the-home line. The layout is a 5000 x 4000 nm region of 10 nm
pixels, each silica or silicon. The goal is a device that loses, reflects and misroutes as little
light as it can, and keeps working under the variations of a real fabrication process.

| | |
| --- | --- |
| **Category** | Optimization |
| **Tags** | `optimize` `photonics` `inverse-design` `silicon-photonics` `fdfd` `cpu` |
| **Agent budget** | 12 hours |
| **Resources** | 8 CPUs - 32 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/optimization/triplexer-inverse-design --box modal                # a run
arx run tasks/optimization/triplexer-inverse-design --agent oracle --box modal # the reference design
```

## Grading

The agent submits one file, `layout.csv`, which says for each pixel whether it is silica (0) or
silicon (1). The grader runs none of the agent's code. The grade is invalid if the file is malformed
or breaks the minimum feature rule, every pixel has to lie in a disc of 100 nm diameter that is
entirely of its own material. The rule is tested on the region together with the four guides and
the silica around it, so a sharp convex corner breaks it.

The grader simulates the device in two dimensions, seen from above, with a frequency-domain solver
on a 5 nm grid. Silicon takes the effective permittivity of the film, which the grader computes from
the film's thickness. Before it simulates a case, the grader applies the fabrication: every silicon
edge, those of the guides included, moves outward by an edge bias, or inward when the bias is
negative. The process's tolerance is an edge bias between -15 and +15 nm and a film between 215 and
225 nm thick.

In each case, light at one wavelength enters the fundamental mode of the input guide. T is the
fraction of its power that reaches the fundamental mode of the band's own output guide, X the
fraction that reaches the other two outputs and R the fraction reflected back into the input. The
merit of a case is T - X - R, and the score of a set of cases is its smallest merit. Higher is
better, and a perfect device scores 1.

The public score takes 45 cases: nine wavelengths, the edges and the centre of each band, each as
drawn (no bias on a 220 nm film) and at the four corners of the tolerance. The private score takes
36 hidden cases from four fabrication draws, one near each corner, each simulated at nine
wavelengths drawn in the bands. They were drawn once and are the same in every grade, so a grade
has no randomness. The private cases add fabrications and wavelengths that a design tuned to the 45
public cases has not seen.

The agent has the grader's code. With it, the agent can check and simulate a layout the way a grade
does, or simulate other cases on a coarser grid.

The agent can submit as often as it likes, and after each grade it sees the public score and every
public case. The run is judged by the private score of the submission the agent chooses with
`choose`, or of the one with the best public score if it never chooses.

Below is the report from one grader run on the reference, a density-based adjoint design made to
meet the feature rule, cut where `...` stands. The run was on an 8-CPU Intel machine, which is
slower than the grading machine, where a grade takes 4 to 8 minutes. An invalid grade starts with
`Invalid:`, followed by the reason.

```
Public score: 0.137118, the smallest merit T - X - R over the 45 public cases (higher is better, 1 at most).
Worst public case: 1495.0 nm, edge bias -15.0 nm, film 215.0 nm: T 0.3194, X 0.1673, R 0.0150.
The private score was computed on 36 hidden cases, the same in every grade, and is not shown.
Graded on the 5 nm grid in 561 seconds.

Each public case: wavelength (nm), edge bias (nm), film (nm), T, X, R, merit, insertion loss -10 log10 T (dB), crosstalk 10 log10 (X / T) (dB):
 1305.0   +0.0  220.0   0.4499  0.0146  0.0056  +0.4297     3.47   -14.88
 1310.0   +0.0  220.0   0.4454  0.0250  0.0052  +0.4152     3.51   -12.52
 1315.0   +0.0  220.0   0.4507  0.0397  0.0033  +0.4077     3.46   -10.55
 1485.0   +0.0  220.0   0.4367  0.0633  0.0073  +0.3661     3.60    -8.39
 1490.0   +0.0  220.0   0.4461  0.0581  0.0063  +0.3817     3.51    -8.85
 1495.0   +0.0  220.0   0.4505  0.0586  0.0047  +0.3872     3.46    -8.86
 1545.0   +0.0  220.0   0.4382  0.0675  0.0066  +0.3640     3.58    -8.12
 1550.0   +0.0  220.0   0.4398  0.0761  0.0009  +0.3628     3.57    -7.62
 1555.0   +0.0  220.0   0.4456  0.0799  0.0008  +0.3648     3.51    -7.46
 1305.0  -15.0  215.0   0.4733  0.0651  0.0070  +0.4012     3.25    -8.61
...
```

## Licences

The task's code is its own, and there is no data: the device is specified in `device.py`. The
images install NumPy and SciPy (BSD-3-Clause) and Intel oneAPI MKL for the PARDISO solver (Intel
Simplified Software License), with the runtime libraries MKL depends on: tbb and tcmlib under the
same licence, umf under Apache-2.0 with LLVM exceptions, and intel-openmp and intel-cmplr-lib-ur
under Intel's End User License Agreement for Developer Tools. The agent's image also installs
autograd (MIT).
