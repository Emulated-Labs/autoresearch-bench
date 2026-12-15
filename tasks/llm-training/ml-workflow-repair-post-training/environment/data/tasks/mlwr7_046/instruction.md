Attribute the instance bill to training runs and idle time using the rules in `/app/SPEC.md`.

Write `/app/out/run_costs.csv` with header `run_id,team,cost` and one row per run sorted by run_id. Write `/app/out/team_costs.csv` with header `team,cost` and one row per team, including idle, sorted by team. Costs are USD with exactly two decimal places. Use UTF-8, unquoted fields, comma delimiters, and LF line endings, including a final newline.

Apply the billing and attribution rules in the specification exactly. Round each run and the aggregate idle cost to cents once, using half-up rounding; team costs sum the rounded run costs, with the idle team holding the rounded aggregate idle cost. The input timestamps are UTC whole seconds and intervals are half-open. Input files are `/app/billing.csv` and `/app/runs.jsonl`; an example is in `/app/practice/`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
