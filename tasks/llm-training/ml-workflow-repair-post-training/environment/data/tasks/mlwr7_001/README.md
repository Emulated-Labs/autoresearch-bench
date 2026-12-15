# Partition path reconciliation

A Parquet tree needs a partition count and a quarantine list. The reference examines the file paths, Parquet metadata and embedded partition columns, then writes the combined result as JSON. The fixtures are synthetic.
