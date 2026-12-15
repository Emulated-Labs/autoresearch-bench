Build a heterogeneous customer-product-country interaction graph from the purchase log.

Write `/app/out/graph.json` as UTF-8 JSON with exactly two top-level objects, `id_maps` and `edges`. `id_maps` has keys `customer`, `product`, `country`, each mapping raw strings to integer node IDs. `edges` has keys `bought`, `rev_bought`, `lives_in`, `rev_lives_in`; each value is an array of rows. Bought rows are `[customer_id, product_id, quantity]`, reverse bought rows are `[product_id, customer_id, quantity]`, and the other rows are `[customer_id, country_id]` and `[country_id, customer_id]`, respectively. Sort each array lexicographically by its first two integers.

Apply the cleaning, filtering, aggregation and ID rules in `/app/SPEC.md`. Quantities are integer sums, exactly representable in float32. Do not add other nodes, edges or fields.

The input is `/app/retail.csv`. Python 3 is available.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
