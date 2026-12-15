Compute D-calibration for the two survival models on the supplied cohort.

Write `/app/out/dcal.json` as one JSON object with exactly the model names `cox` and `weibull`. Each value has exactly `bins`, `chi2`, `p`, and `pass`: `bins` is an array of ten decimal strings in ascending bin order, `chi2` and `p` are decimal strings, and `pass` is a JSON boolean. Round bin totals and chi2 to six decimal places and p to eight, using round-half-even; retain trailing zeroes. Compute the statistic and p from unrounded totals.

`/app/test.csv` has one row per subject with `id`, observed `time`, and `event` (1 for event, 0 for censoring). Each `/app/curves/<model>.csv` has one row per subject, an `id` column and increasing numeric time columns containing survival probabilities. Use the rules in `/app/SPEC.md`. The inputs are valid and have matching IDs. Python, NumPy, SciPy and lifelines are installed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
