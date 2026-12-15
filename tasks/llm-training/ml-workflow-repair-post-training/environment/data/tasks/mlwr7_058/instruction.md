Compute the error budget ledger for the enabled Sloth SLOs from the counter samples.

Read /app/SPEC.md, /app/slos/embedding.yaml, /app/slos/gateway.yaml, /app/slos/inference.yaml and /app/counters/hourly.csv. Write /app/out/budgets.csv as UTF-8 CSV with the header service,slo,total,bad,budget,remaining and one row per enabled SLO, sorted by service then SLO name. Write total and bad as base-10 integers and budget and remaining with exactly six digits after the decimal point. Apply the selection, query, reset and rounding rules in /app/SPEC.md; negative remaining budgets are valid.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
