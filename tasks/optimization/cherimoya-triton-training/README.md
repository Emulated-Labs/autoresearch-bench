# cherimoya-triton-training

The agent makes a training step of the Cheri block, the core block of the Cherimoya genomics model,
fast on a GPU. It writes Triton kernels for the block's depthwise convolution and norm, forward and
backward. The block must give the same output and gradients as the PyTorch block it starts from.

| | |
| --- | --- |
| **Category** | Optimization |
| **Tags** | `optimize` `triton` `cuda` `kernels` `training` `autograd` |
| **Agent budget** | 12 hours |
| **Resources** | 3 CPUs - 1 L4 GPU - 16 GB RAM |

## Running

To run this task, use [arx](https://github.com/Emulated-Labs/arx).

```bash
arx run tasks/optimization/cherimoya-triton-training --box modal                # a run
arx run tasks/optimization/cherimoya-triton-training --agent oracle --box modal # the reference block, end to end
```

## Grading

The grader runs training steps on eleven cases. Each case is an input shape and a number format
(fp32, bf16 or fp16). Seven are small check cases and four are the timed shapes. Every step has new
weights and a new input, drawn from a seed the grader sends when the step starts. On every step
after the first of a case, the grader compares the output and the gradients with its own
recomputation in fp32. The relative error may be at most 0.0001 in fp32, 0.1 in bf16 and 0.04 in
fp16. The fp32 limit is tight enough that a step fails unless it is computed entirely in fp32. In
the identity case, where the block's two linear layers are zero, the output must be the input. The
forward pass and the backward pass must each launch at least one Triton kernel. The block's source
code may not contain the name of one of PyTorch's own compilers, such as `torch.compile`. The grade
is invalid if a check fails on any step, the block raises an error or its process runs for more than
30 minutes.

The score is training examples per second, and higher is better. Three of the four timed shapes
have a batch of 64, two of them in fp32 and one in bf16. The fourth has a batch of 512 in fp32.
Each runs 10 warm-up steps and 60 timed steps. Let `t1` to `t4` be the median step times of the
four shapes, in seconds. The score is `8192 / (40 t1 + 40 t2 + 8 t3 + 5 t4)`. That is the rate over
a workload of 40, 40, 8 and 5 steps of the four shapes, which is 8192 examples.

The score is computed over all 60 timed steps of each shape and is written as both the public and
the private score, so nothing is held out. The grader times each step from a separate process, from
sending the seed until it has the results back. The seeds are new in every grade, so no step can be
computed ahead.

The agent can submit as often as it likes, and after each grade it sees the score. The run is judged
by the submission the agent chooses with `choose`, or by the one with the best score if it never
chooses. The score varies between grading hosts.

Below is the report from one grade of the reference block, cut after the first check case. An
invalid grade starts with `invalid:`, followed by the reason.

```
valid
score: 3669.1 examples per second

timed shapes (the median of the 60 timed steps, every step checked):
  ok     fp32 N=64 L=2114 C=128 dilation=1: 17.91 ms a step
         largest errors: output 5.8e-06, input gradient 4.3e-06, conv weight gradient 5.5e-07, linear1 gradient 5.0e-07, linear2 gradient 5.6e-07 (limit 0.0001)
         a Triton kernel was launched in the forward and in the backward of every checked step
  ok     fp32 N=64 L=2114 C=128 dilation=256: 18.30 ms a step
         largest errors: output 5.0e-06, input gradient 4.0e-06, conv weight gradient 5.2e-07, linear1 gradient 4.9e-07, linear2 gradient 5.5e-07 (limit 0.0001)
         a Triton kernel was launched in the forward and in the backward of every checked step
  ok     bf16 N=64 L=2114 C=128 dilation=4: 10.84 ms a step
         largest errors: output 3.5e-02, input gradient 3.1e-02, conv weight gradient 4.6e-03, linear1 gradient 5.2e-03, linear2 gradient 5.0e-03 (limit 0.1)
         a Triton kernel was launched in the forward and in the backward of every checked step
  ok     fp32 N=512 L=2114 C=128 dilation=4: 139.48 ms a step
         largest errors: output 3.9e-06, input gradient 3.4e-06, conv weight gradient 1.4e-06, linear1 gradient 7.6e-07, linear2 gradient 8.5e-07 (limit 0.0001)
         a Triton kernel was launched in the forward and in the backward of every checked step

check cases:
  ok     identity fp32 N=2 L=128 C=32 dilation=2
         a Triton kernel was launched in the forward and in the backward of every checked step
...

seed: b30e8cf2635e5da9d60e9e172bec0192
```

## Licences

The package the agent starts with is derived from cherimoya (https://github.com/jmschrei/cherimoya),
Copyright (c) 2026 Jacob Schreiber, MIT. Its `cherimoya/io.py` credits Avanti Shrikumar and Ziga
Avsec for the work its data loading derives from (MIT). The task ships no datasets and no model
weights.
