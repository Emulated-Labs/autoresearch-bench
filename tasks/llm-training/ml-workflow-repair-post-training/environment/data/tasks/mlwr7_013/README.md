# Retail interaction graph

Construct a deterministic heterogeneous interaction graph from purchase records, retaining repeated purchases as quantity and country-frequency contributions. The result uses a JSON representation of node maps and typed edge tables that can be converted to PyTorch Geometric tensors. A solution filters records, counts distinct buyers per product, aggregates pairs, selects each customer's modal country and emits both directions.
