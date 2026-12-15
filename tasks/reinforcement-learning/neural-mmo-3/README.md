# neural-mmo-3

The agent trains one recurrent policy, starting from random weights. The policy plays all 64
players of a Neural MMO 3 world. Neural MMO 3 is a game with terrain, resources, enemies and a
market. The goal is for every player to get as far as possible in both of its skills, combat and
profession, in worlds the policy has never seen.

| | |
| --- | --- |
| **Category** | Reinforcement learning |
| **Tags** | `reinforcement-learning` `multi-agent` `neural-mmo` `pufferlib` `from-scratch` |
| **Agent budget** | 12 hours |
| **Resources** | 6 CPUs - 1 L40S GPU - 16 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/reinforcement-learning/neural-mmo-3 --box modal                # a run
arx run tasks/reinforcement-learning/neural-mmo-3 --agent oracle --box modal # the reference: three hours of the starter's PPO, end to end
```

## Grading

The agent submits two files, the network's weights and a small file that gives the network's size.
The grader runs none of the agent's code. The network's design is fixed. It has a linear encoder,
recurrent MinGRU layers and a linear decoder. There are 1, 2 or 4 MinGRU layers, with a hidden size
from 32 to 512. The agent chooses the number of layers, the hidden size and the weights. The grader
first checks the two files. Every weight must be finite and at most 10000 in magnitude, and every
output of the network must be finite in every world. If a check fails or playing the graded worlds
takes more than 30 minutes, the grade is invalid.

A grade plays every graded world once for 4096 steps, which is one episode. At every step each
player takes the action the network scores highest. A player gains a combat level by defeating an
enemy or a player of at least its own level. It gains a profession level by harvesting a resource
with a good enough tool. A player's progress is (min(combat level, profession level) - 1) / 39, so
it is 0 until both levels are above 1. For each player, the grader takes its best progress at any
step. The score of an episode is the mean of these over its 64 players. There are three kinds of
world, which differ in how many enemies and resources they hold. The score of a set of worlds
averages the episode scores within each kind and then averages the three kinds. It runs from 0 to
1, and higher is better.

A world is a map of 256 by 256 tiles made from a seed. The agent has the 24 public worlds, 8 of
each kind, which give the public score. The 48 private worlds, 16 of each kind, exist only in the
grader and give the private score. No seed is in both sets. The agent can make training worlds from
any seed.

A grade has no randomness. The agent has a copy of the evaluator, the code that plays the worlds,
and it gives exactly the public score of a grade. The agent can submit as often as it likes, and
after each grade it sees the public score and the mean score of each kind of public world. The run
is judged by the private score of the submission the agent chooses with `choose`, or of the one with
the best public score if it never chooses.

Below is the report from a grade of the untrained starting point. An invalid grade starts with
`invalid:`, followed by the reason.

```
valid
public score: 0.00000
public strata (world kinds): 0: 0.00000, 1: 0.00000, 2: 0.00000
policy: hidden_size 128, num_layers 2
public evaluation: 24 worlds of 4096 steps in 9.3 s
```

## Licences

The game and the network are PufferLib's C code, and the starter code includes PufferLib's PyTorch
policy classes. Both are under the MIT licence (`tests/evaluator/pufferlib/LICENSE`).
