Remove near-duplicates from a text shard using the documented MinHash procedure.

Write `/app/drop_ids.txt` with the dropped document IDs in strictly increasing numeric order, one decimal integer per line and a final newline. Apply the procedure exactly, including candidate generation and the protected-ID rule; preserve all other documents.

Read `/app/data/shard.parquet`, whose unique integer `id` and string `text` columns contain the documents, `/app/data/holdout_ids.txt`, which lists protected IDs one per line, and `/app/SPEC.md`, which gives the procedure. Python 3.11, datasketch 1.6.5 and pyarrow 19.0.1 are installed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
