# Billing and attribution

`billing.csv` has columns `instance_id,instance_type,pricing_model,usage_start,usage_end,hourly_rate,interrupted`. Rates are USD per hour. `pricing_model` is `spot` or `on-demand`; `interrupted` is `true` or `false`. Each row is a separate charge, even if intervals overlap. `runs.jsonl` contains objects with `run_id`, `team`, `instance_id`, `start`, `end`, and `final_metric`. A run is active on its instance throughout `[start,end)`; the metric and instance type do not affect cost.

For each billing row, let duration be end minus start in seconds. If it is interrupted spot usage, discard the partial hour at the end: replace duration by the greatest whole multiple of 3600 seconds at most duration. If the resulting duration is zero, the row costs zero. Otherwise its billed interval starts at usage_start and lasts the larger of the resulting duration and 60 seconds. Each second of this interval costs hourly_rate / 3600. Divide that cost equally among all runs active on the same instance during that second. If none is active, assign it to idle. Keep exact values until the rounding described in the instruction.

For `sample-a` in `/app/practice/`, sample-1 runs alone for 900 seconds, shares 900 seconds with sample-2, and sample-2 runs alone for 900 seconds. Each run receives $1.35; the last 900 seconds cost $0.90 and go to idle.
