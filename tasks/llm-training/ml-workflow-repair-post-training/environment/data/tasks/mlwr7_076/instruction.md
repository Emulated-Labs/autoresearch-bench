Find embedding collapse onset in each training run. Some epochs use different probe IDs.

Write `/app/out/collapse.json` (at most 4096 bytes) as a JSON object keyed by run directory name. Each value has exactly two fields: `onset`, an epoch number or null, and `effective_rank`, a six-decimal string or null. Use null for both if the run never collapses. Round rank to six decimal places, ties to even.

Ignore epochs whose ordered ID list differs from `/app/probe_ids.json`. Sort the remaining epochs numerically. For each, L2-normalize each embedding row, calculate the population standard deviation of each column, then average those deviations and multiply by the square root of the number of columns. Collapse begins at the first of two successive valid epochs with statistic strictly below 0.2. For the onset epoch, center the original embedding matrix by column, normalize its singular values to sum to one, and calculate exp(-sum(p*log(p))), taking zero terms as zero. Calculate in float64.

The arrays and corresponding ID lists are `/app/runs/<run>/epoch_<number>.npy` and `/app/runs/<run>/epoch_<number>.json`. NumPy is installed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8192 MB RAM, no GPU, no internet access.
