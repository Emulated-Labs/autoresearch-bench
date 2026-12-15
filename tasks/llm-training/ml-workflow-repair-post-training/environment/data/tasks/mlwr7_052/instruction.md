Determine team quota overruns from tracker records and time-varying ownership.

Write `/app/out/quota.json` as one JSON object keyed by every team in `/app/policy/quotas.yaml`. Each value has exactly `total_g` (number, grams rounded to three decimal places using half-even), `overrun_run` (run ID or null), and `held_runs` (lexicographically sorted array of distinct run IDs).

Every CSV row counts, including relaunches sharing a run ID. Assign a row to the team in the latest ownership record for its project whose `valid_from` is at or before its `start_time`. For each team, accumulate emissions in start-time order, breaking ties by CSV row order. The overrun run is the first row whose cumulative grams strictly exceed the team's quota. A held run is one whose earliest row assigned to that team starts strictly after the overrun row's start plus its duration in seconds. If there is no overrun, the held list is empty. Convert kilograms to grams exactly before summing and rounding. Timestamps share one naive time zone.

Inputs are `/app/emissions/emission.csv`, `/app/policy/ownership.csv`, and `/app/policy/quotas.yaml`; the CSV uses eco2ai 0.3.10 columns; `experiment_description` is the run ID. A worked example is in `/app/practice/`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
