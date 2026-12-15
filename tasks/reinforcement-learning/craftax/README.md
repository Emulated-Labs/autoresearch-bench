# craftax

The agent trains a recurrent policy for Full Craftax, starting from random weights. Full Craftax is
a survival and crafting game played over nine floors of procedurally generated worlds. The goal is
to earn as many of the game's 67 achievements as possible in worlds the policy has never seen.

| | |
| --- | --- |
| **Category** | Reinforcement learning |
| **Tags** | `reinforcement-learning` `craftax` `open-ended` `generalization` `policy-training` `from-scratch` |
| **Agent budget** | 12 hours |
| **Resources** | 6 CPUs - 1 L40S GPU - 16 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/reinforcement-learning/craftax --box modal                # a run
arx run tasks/reinforcement-learning/craftax --agent oracle --box modal # the reference: three hours of the starter's PPO, end to end
```

## Grading

The agent submits two files, the network's weights and a small file that gives the network's size.
The grader runs none of the agent's code. The network's design is fixed. It has a linear encoder,
recurrent MinGRU layers and a linear decoder. There are 1, 2 or 4 MinGRU layers, with a hidden size
from 32 to 512. The agent chooses the number of layers, the hidden size and the weights. The grader
first checks the two files. Every weight must be finite and at most 1000 in magnitude, which keeps
the network's outputs finite. If a check fails or playing the graded worlds takes more than 30
minutes, the grade is invalid.

A grade plays one episode in each graded world. An episode starts with the network's state at zero.
At every step the player takes the action the network scores highest. The episode ends when the
player dies or after 20,000 actions. Each achievement has a weight of 1, 3, 5 or 8 by difficulty,
and the 67 weights sum to 226. The score of an episode is the summed weight of the achievements the
player earned, divided by 226. The score of a set of worlds is the mean over its episodes, from 0
to 1. Higher is better.

A world is made from a 32-bit seed. The agent has the 128 public worlds, which give the public
score. The 512 private worlds exist only in the grader and give the private score. The agent can
make training worlds from any seed.

A grade has no randomness. The agent has a copy of the evaluator, the code that plays the worlds,
and it gives exactly the public score of a grade. The agent can submit as often as it likes, and
after each grade it sees the public score and the lengths of the public episodes. The run is judged
by the private score of the submission the agent chooses with `choose`, or of the one with the best
public score if it never chooses.

Below is the report from a grade of the untrained starting point. An invalid grade starts with
`invalid:`, followed by the reason.

```
valid
public score: 0.00000
  the mean achievement score of its 128 episodes, one in each of its worlds
actions per episode: mean 245.3, longest 338, 0 of 128 at the 20000-action cap
```

## Licences

The game and the network are PufferLib's C code, and the starter code includes PufferLib's PyTorch
layers. Both are under the MIT licence (`tests/evaluator/pufferlib/LICENSE`).
