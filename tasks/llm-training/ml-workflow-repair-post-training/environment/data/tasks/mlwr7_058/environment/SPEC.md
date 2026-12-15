# Ledger rules

Each file in /app/slos/ is a Sloth prometheus/v1 specification. Include an SLO when labels.ledger_enabled is the string `true`; omit it when `false`.

For each metric in an event query, select CSV series with the same metric name and matching labels. `=` means equal, `!=` means unequal, and `=~` means a full-string regular-expression match. An absent label is the empty string. For example, `route=~"infer|embed"` matches `infer` and `embed`, not `inference`; `code!="200"` matches `500` and an empty code.

A series is identified by its metric and all four label columns. Sort its samples by hour. For every consecutive pair, add current minus previous if current is at least previous; otherwise add current. Do not count the first sample. For example, samples 10, 15, 2, 9 have increase 14.

In the queries, `sum(rate(metric{...}[{{.window}}]))` means the sum of these increases for selected series, in events. Subtract query terms normally: for example, a count increase of 25 minus a bucket increase of 21 gives 4. Use total_query for total and error_query for bad.

Budget is total times (1 minus objective divided by 100); remaining is budget minus bad. Use decimal arithmetic and round each final value to six decimal places, round-half-even. For example, total 14, bad 2 and objective 90 yield budget 1.400000 and remaining -0.600000. Rounding 1.2345665 gives 1.234566.
