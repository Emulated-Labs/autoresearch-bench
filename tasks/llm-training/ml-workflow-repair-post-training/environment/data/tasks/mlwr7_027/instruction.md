Audit a Redis prediction cache across a model rollout. Identify requests served a cached prediction from a different model than the one live at request time, and compute the cache hit ratio.

Write `/app/out/cache_audit.json` as one JSON object with exactly two fields: `hit_ratio`, a string formatted to six decimal places, and `stale_request_ids`, an array of request IDs sorted lexicographically. The ratio is hits divided by all requests.

Replay `/app/redis_monitor.log` in file order. Match each request to the first GET on its `client` at or after its `timestamp`; its key must be computed by `/app/app/cache.py` using the deployment settings at request time. Each request has one such GET. A GET hits if the key exists and its expiration is strictly later than the GET time. SET stores the model live at SET time and expires EX seconds later; DEL removes its keys and FLUSHDB clears the database. A hit is stale if its stored model differs from the model live at request time. Times are Unix seconds; deployment changes apply at their stated time. `/app/requests.jsonl` and `/app/deploy_events.json` provide the requests and deployment settings.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
