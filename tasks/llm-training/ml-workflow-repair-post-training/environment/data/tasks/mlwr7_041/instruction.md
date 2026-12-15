Recompute the evaluation metrics for six reward model checkpoints and select one to ship. The logged metrics in the trainer state used different rules.

Write `/app/out/eval.json` as one JSON object with exactly `checkpoints` and `best_step`. `checkpoints` is an array sorted by increasing step, with one object per checkpoint containing exactly `step` (integer), `accuracy` and `loss` (strings with six digits after the decimal point). `best_step` is an integer.

For each checkpoint, keep the first row for each `pair_id` in file order. Accuracy is the mean of 1 for chosen reward greater than rejected reward, 0.5 for equality, and 0 otherwise. Loss is the mean of `-logsigmoid(chosen_reward - rejected_reward - margin)` plus the coefficient in the trainer state times the mean of `(chosen_reward + rejected_reward)^2`. Select the highest unrounded accuracy, breaking ties by lowest unrounded loss, then earliest step. Round displayed metrics to six decimal places using nearest, ties to even.

The inputs are `/app/ckpt-*/eval_rewards.jsonl` and `/app/trainer_state.json`; each line of a rewards file is a JSON object.

Time limit: 30 minutes. Machine: 4 CPU cores, 8192 MB memory, no GPU, no internet access.
