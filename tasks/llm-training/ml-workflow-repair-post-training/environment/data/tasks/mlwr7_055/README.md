# Shard deduplication

Compute the connected components of verified MinHash LSH candidates and select a keeper in each component using the documented precedence rules. The result is the ordered set of IDs to remove. A solution can build signatures and index them incrementally, verify candidate similarities using exact sets, and use disjoint sets to maintain components.
