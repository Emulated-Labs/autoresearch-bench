Reproduce the filtered exact-search results for the logged support queries against the local Qdrant collection.

Write `/app/out/results.jsonl`, one JSON object per query in input order, with exactly the fields `qid` (string) and `ids` (array of integer point IDs). Apply the query's filter using `/app/SPEC.md`, cosine similarity and score threshold; retain scores greater than or equal to the threshold, order by decreasing score and break ties by increasing ID, then take `limit` IDs. Return an empty array when nothing qualifies.

The collection is `support` in `/app/qdrant_snapshot/`; `/app/queries.jsonl` contains one object per line with `qid`, `vector`, `limit`, `score_threshold` and Qdrant `filter`. The collection uses 384-dimensional vectors. The snapshot is read-only; copy it to a writable location before opening it in local mode. The installed `qdrant-client` supports local exact search. Filter semantics are described in `/app/SPEC.md`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
