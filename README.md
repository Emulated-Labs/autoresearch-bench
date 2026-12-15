<p align="center">
  <img alt="Autoresearch Bench" width="100%" src="assets/logo.svg">
</p>

<p align="center">
  <a href="https://www.autoresearch-bench.com/leaderboard"><img alt="Leaderboard" src="https://img.shields.io/badge/leaderboard-autoresearch--bench.com-bb9af7?style=flat-square"></a>
  <a href="https://www.autoresearch-bench.com"><img alt="Website" src="https://img.shields.io/badge/website-autoresearch--bench.com-7aa2f7?style=flat-square"></a>
  <a href="https://github.com/Emulated-Labs/arx"><img alt="Harness" src="https://img.shields.io/badge/harness-arx-9ece6a?style=flat-square"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-787878?style=flat-square"></a>
</p>

[Autoresearch Bench](https://www.autoresearch-bench.com) measures how far an AI agent gets on a real
research problem when it is given a machine, a starting point and many hours. Each task asks the agent
to improve one measured quantity (a speedup, a held-out loss, an F1, a physical quantity), and the agent
works the way a researcher does: it forms ideas, builds them, and submits as often as it likes. Every
submission is graded while the agent keeps working, in a fresh container on the task's own pinned
hardware, GPUs included, and the agent sees its public score and the grader's report. Where a task
has a held-out part, its result is scored on data or instances the agent never sees.

Each task's score is raw: the quantity it measures (seconds, an F1, a held-out loss), never curved
or capped by a reference built for the task.

Results are on the [leaderboard](https://www.autoresearch-bench.com/leaderboard). Runs use
[arx](https://github.com/Emulated-Labs/arx), the harness that keeps an agent working for the whole
budget and grades its submissions on Modal.

## Leaderboard

Models and agent harnesses are ranked on the [leaderboard](https://www.autoresearch-bench.com/leaderboard)
over the 22 tasks of v1.1, with two runs of each model on every task. How runs are scored and
combined across tasks is described on the [scoring page](https://www.autoresearch-bench.com/scoring).

<!-- leaderboard:start -->
<p align="center">
  <a href="https://www.autoresearch-bench.com/leaderboard">
    <img alt="Leaderboard: 1. GPT-6.2 Astra (xhigh) (Codex) 0.79; 2. Gemini 4 Neon (xhigh) (Antigravity) 0.78; 3. Claude Fable 5.2 (xhigh) (Claude Code) 0.76; 4. Claude Opus 5.5 (xhigh) (Claude Code) 0.72; 5. GPT-6.2 Sol (xhigh) (Codex) 0.68; 6. Gemini 4 Carbon (high) (Antigravity) 0.67; 7. Kimi K3.1 Pro (xhigh) (Kimi Code CLI) 0.47; 8. Inkling 2 Small (max) (Claude Code) 0.35" width="98%" src="assets/leaderboard.svg">
  </a>
</p>
<!-- leaderboard:end -->

## Tasks

This repository has 26 tasks in four groups, 22 of which are ranked on the v1.1 leaderboard. Each lives in
`tasks/<group>/<task>/` as a [Harbor](https://github.com/harbor-framework/harbor) task with a
grading section added, and its own README says what it measures, how the grader works, and what was
measured on it.

| Group | Task | Agent's machine | Score |
| --- | --- | --- | --- |
| Optimization | [cherimoya-triton-training](tasks/optimization/cherimoya-triton-training) | L4 | training examples per second on an L4 over a fixed workload of the four timed shapes, ... |
| Optimization | [circuit-tracer-speedup](tasks/optimization/circuit-tracer-speedup) | L40S | median time and peak memory |
| Optimization | [dbscan-speedup](tasks/optimization/dbscan-speedup) | L40S | no single score |
| Optimization | [hutter-prize-compression](tasks/optimization/hutter-prize-compression) | 4 CPUs | bytes |
| Optimization | [qwen-multi-token-prediction-speedup](tasks/optimization/qwen-multi-token-prediction-speedup) | L40S | decode tokens per second x min(1, 23 GB / peak GPU memory), the geometric mean over eight ... |
| Optimization | [spin-glass-ground-states](tasks/optimization/spin-glass-ground-states) | 8 CPUs | mean energy per spin, lower is better |
| Optimization | [triplexer-inverse-design](tasks/optimization/triplexer-inverse-design) | 8 CPUs | the smallest merit T - X - R over a set of simulated cases, higher is better and 1 at most |
| Scientific ML | [auxiliary-channel-protocol](tasks/scientific-ml/auxiliary-channel-protocol) | 8 CPUs | transfer |
| Scientific ML | [ca1-realtime-position-decoding](tasks/scientific-ml/ca1-realtime-position-decoding) | 8 CPUs | the median position error in cm over the scored frames, lower is better |
| Scientific ML | [calcium-source-extraction](tasks/scientific-ml/calcium-source-extraction) | 8 CPUs | quality-weighted F1, 0 to 1 |
| Scientific ML | [cell-instance-segmentation](tasks/scientific-ml/cell-instance-segmentation) | L40S | mean average precision of instance matches over IoU thresholds 0.5 to 0.95, on the public ... |
| Scientific ML | [ecg-digitization](tasks/scientific-ml/ecg-digitization) | L40S | 10 log10 of the mean over the records of each record's signal-to-noise ratio after ... |
| Scientific ML | [glass-melt-structure](tasks/scientific-ml/glass-melt-structure) | L40S | Wright R_chi between the predicted and the measured held-out D(r), lower is better |
| Scientific ML | [manifold-representation](tasks/scientific-ml/manifold-representation) | 4 CPUs | mean over the nine suites of a set of how well each suite's objects are recovered |
| Scientific ML | [regulatory-dna-design](tasks/scientific-ml/regulatory-dna-design) | 4 CPUs | the held-out z-score of the designed sequences on the developmental track |
| Scientific ML | [strong-lensing-convergence](tasks/scientific-ml/strong-lensing-convergence) | 4 x TPU v6e | coefficient of determination (R^2) over all scoring-annulus pixels of the smoothed ... |
| Scientific ML | [terrain-generation](tasks/scientific-ml/terrain-generation) | 4 x H100 | FID of generated elevation crops against crops of held-out tiles, lower is better |
| LLM training | [cell-labeling-computer-use](tasks/llm-training/cell-labeling-computer-use) | H100 | mean over the six groups of the instance mAP of the group's hidden image, with strict IoU ... |
| LLM training | [math-post-training](tasks/llm-training/math-post-training) | H100 | accuracy of the submitted checkpoint under the fixed decode, from 0 to 1, on the 250 ... |
| LLM training | [ml-workflow-repair-post-training](tasks/llm-training/ml-workflow-repair-post-training) | 4 x H100 | the share of episodes passed, from 0 to 1, three Terminus-2 episodes an item under three ... |
| LLM training | [neiss-injury-coding](tasks/llm-training/neiss-injury-coding) | H100 | the coding score on the public or the private half of the hidden cases |
| LLM training | [polyglot-tooling-post-training](tasks/llm-training/polyglot-tooling-post-training) | 4 x H100 | the share of episodes passed, from 0 to 1, three Terminus-2 episodes an item under three ... |
| LLM training | [posthog-company-onboarding](tasks/llm-training/posthog-company-onboarding) | H100 | the answer score on the public or the private half of the hidden questions |
| LLM training | [reasoning-adapter](tasks/llm-training/reasoning-adapter) | L40S | exact-answer accuracy on the public and the private hidden puzzles |
| Reinforcement learning | [craftax](tasks/reinforcement-learning/craftax) | L40S | mean achievement score, 0 to 1 |
| Reinforcement learning | [neural-mmo-3](tasks/reinforcement-learning/neural-mmo-3) | L40S | mean over the three kinds of world of the mean episode score, where an episode's score is ... |

## Running the benchmark

Install [arx](https://github.com/Emulated-Labs/arx), which needs a Modal account. The agent works
in a Modal sandbox and the judge grades on Modal (tasks that request Cloud TPUs run on Compute
Engine boxes with `--box new`). Then run a task with your agent:

```bash
git clone https://github.com/Emulated-Labs/autoresearch-bench
export CLAUDE_CODE_OAUTH_TOKEN=...          # from `claude setup-token`, or ANTHROPIC_API_KEY
arx run autoresearch-bench/tasks/optimization/spin-glass-ground-states --box modal --model claude-opus-5-5
arx status <run>                            # every submission with its scores, and the result
```

To check a task end to end without a model, `arx run <task> --agent oracle` runs the task's
`solution/solve.sh` through the same path. If a task does not build or grade as its README says,
please [open an issue](https://github.com/Emulated-Labs/autoresearch-bench/issues).

## Contributing

We welcome new tasks and fixes to existing ones. A good task is a real research problem with a raw,
objectively measured score, clear headroom over the best known method, and a grade that takes
minutes on one machine. [CONTRIBUTING.md](CONTRIBUTING.md) says how to propose a task, build it,
and check it.

**Found a problem with a task?** Open an issue: an agent reaching a score without doing the work, an
instruction that disagrees with the grader, a grader that accepts a wrong result, or an environment
that no longer builds. Fixes are as welcome as new tasks.

## Citation

If you use Autoresearch Bench, please cite it as on [autoresearch-bench.com](https://www.autoresearch-bench.com).
GitHub's "Cite this repository" button (from [CITATION.cff](CITATION.cff)) gives the same citation.

```bibtex
@misc{peters2026autoresearchbench,
  title        = {{Autoresearch Bench}: Evaluating Agents on Iterative Research Tasks},
  author       = {Peters, Ryan and Patllollu, Sid and Wang, Joseph and Prakash, Amit and
                  Nataraja, Lalithadithya and Sauers, Scott and French, Cole and
                  Frenz, Mark and Lee, Eng Hock and Goslin, Alex},
  year         = {2026},
  month        = nov,
  organization = {Emulated},
  url          = {https://www.autoresearch-bench.com/},
  note         = {Version 1.1}
}
```

## Contributors

Autoresearch Bench is built by the team at [Emulated](https://www.autoresearch-bench.com), with
thanks to everyone who has reviewed tasks and reported problems.

## License

The code in this repository is under the [Apache License 2.0](LICENSE). Some tasks ship or fetch
third-party data and code under their own licences, which each task's README names.
