Aggregate the final returns of the configurations in the run archive into normalized interquartile means and bootstrap intervals.

Write `/app/out/iqm.json` as one JSON object keyed by every algorithm in `/app/manifest.json`. For a complete algorithm use `{"iqm":"0.1234","ci":["0.123","0.456"]}` with fixed decimal places; for an incomplete one use the string `"incomplete"`. Include no other keys.

For each algorithm, task and seed in the manifest, a run is valid if its final `total_timesteps` reaches that task's budget. Choose the lexicographically latest timestamp among valid runs. A missing valid run makes the algorithm incomplete. A run's return is the arithmetic mean of its last three `ep_rew_mean` rows. Normalize it as `(return - random) / (reference - random)` using `/app/ref_scores.json`; do not clip. For each complete algorithm arrange scores as a seed-by-task matrix in manifest order. Pass all complete matrices in alphabetical algorithm order to `rliable.library.get_interval_estimates`, using `rliable.metrics.aggregate_iqm` and `reps=2000`, immediately after calling `numpy.random.seed(0)`; use its other defaults. Round IQM to four and interval endpoints to three decimal places.

The archive is under `/app/runs`; budgets are in `/app/budget.json`. NumPy and rliable are installed; `/app/EXAMPLE.md` illustrates the bootstrap.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
