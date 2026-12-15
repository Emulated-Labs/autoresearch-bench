# spin-glass-ground-states

The agent writes a solver for three-dimensional Edwards-Anderson spin glasses with +-1 couplings
that looks for ground states, the spin settings of lowest energy. Given an instance and a few
seconds, the solver returns spins with as low an energy as it can find.

| | |
| --- | --- |
| **Category** | Optimization |
| **Tags** | `optimize` `spin-glass` `combinatorial-optimization` `statistical-physics` `heuristics` `cpu` |
| **Agent budget** | 12 hours |
| **Resources** | 8 CPUs - 16 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/optimization/spin-glass-ground-states --box modal                # a run
arx run tasks/optimization/spin-glass-ground-states --agent oracle --box modal # the starting solver
```

## Grading

An instance is an L x L x L cubic lattice of spins with periodic boundaries. Each spin is +1 or -1.
Each of the 3 L^3 bonds between neighbours has a coupling of +1 or -1, and exactly half of the
couplings are +1. To get the energy H, multiply each bond's coupling by the two spins it joins, add
the products over all bonds and change the sign.

A grade draws 48 new instances from random seeds, 16 of each size L = 24, 28 and 32. Nothing about
an instance can be known before its grade.

The grade builds the solver on the grading machine and runs it once on each instance, one call at a
time. A call has 4 seconds for L = 24, 6 for L = 28 and 8 for L = 32, and has to print exactly L^3
spins. If the build fails, a call exits with an error or prints anything else, or the solver goes
over a time or memory limit, the grade is invalid.

The grader computes the energy of the returned spins from the couplings it drew. The score is the
mean energy per spin, H / L^3, over all 48 instances, and lower is better. It is written as both the
public and the private score, so nothing is held out.

Every coupling has magnitude 1, and half are +1 and half are -1, so no instance has stronger bonds
or more +1 bonds than another. This keeps two grades of one solver close. The sizes start at L = 24
because smaller lattices are easy to bring close to the ground state in a few seconds. They would
make grades differ more and do little to rank solvers.

The agent can submit as often as it likes, and after each grade it sees the score. The run is judged
by the submission the agent chooses with `choose`, or by the one with the best score if it never
chooses.
