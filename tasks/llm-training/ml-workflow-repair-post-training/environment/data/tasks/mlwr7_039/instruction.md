Attribute the best finished configuration in each BOHB bracket to its sampling method, and identify the overall incumbent.

Write `/app/out/brackets.csv` with header `session,iteration,top_budget,config_id,loss,model_based_pick,optimizer,lr,momentum` and one row per bracket sorted by session then numeric iteration. Write `/app/out/incumbent.json` as an object with exactly `session`, `config_id`, `loss`, and `model_based_pick`. IDs are hyphen-separated triples; losses have six decimal places in CSV and are numbers rounded to six decimals in JSON. Top budgets are integers; learning rates and momentum use six significant digits; booleans in CSV are lowercase. An inactive momentum is empty.

A bracket is a session and the first component of a configuration ID. Its top budget is the largest budget recorded there, including crashes. Among results at that budget with non-null result and finite loss, choose minimum loss, breaking ties by earliest wall-clock finish. If none qualifies, write `none` in config_id and leave all later fields empty. The incumbent is selected the same way among valid budget 27 results across sessions. Configurations are identified within their session. Finish timestamps are elapsed seconds; add the session's start from `sessions.json` to get wall-clock time.

The JSON-lines logs and session starts are in `/app/bohb/`. Each config record is `[id, config, info]`; info contains `model_based_pick`; each result record is `[id, budget, timestamps, result, exception]`.

Time limit: 30 minutes. Machine: 4 CPUs, 8 GB RAM, no GPU, no internet access.
