Summarize the partitioned Parquet files in `/app/events` and identify files that cannot be included.

Write `/app/out/result.json` as a UTF-8 JSON object with exactly two fields: `partitions` and `quarantine`. `partitions` is an array of arrays `[country, day, source, rows]`, one per partition, sorted lexicographically by the three strings. `rows` is the sum of Parquet row counts in that partition. `quarantine` is a lexicographically sorted array of paths relative to `/app/events`.

A file belongs in quarantine if it is not at exactly `country=VALUE/day=VALUE/source=VALUE/filename.parquet`, cannot be opened as Parquet, or has an embedded partition-key column containing any value different from its path value. Decode each path VALUE once as UTF-8 percent encoding before comparison and output. For example, `country=New%20Zealand` means `New Zealand`; an embedded `country` value of `Japan` conflicts with `country=Brazil`. A file without an embedded key column is valid. All files in the tree are candidates. For example, a file missing the `source=...` directory is quarantined. Add counts from valid files sharing a partition; for example, counts 2 and 3 become 5.

`/app/events` and PyArrow 16.1.0 are provided.

Time limit: 30 minutes. Machine: 4 CPU cores, 8192 MB memory, no GPU, no internet access.
