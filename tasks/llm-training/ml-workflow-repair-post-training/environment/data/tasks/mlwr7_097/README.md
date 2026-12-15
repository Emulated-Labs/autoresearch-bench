# Filtered support search

Find the exact top IDs for a collection of vector queries with nested payload filters. The local collection and queries are deterministic synthetic data. A solution can copy the storage directory, open it with the installed Qdrant client, obtain exact cosine scores for all points, apply the specified filter semantics to their payloads, and order the results as specified.
