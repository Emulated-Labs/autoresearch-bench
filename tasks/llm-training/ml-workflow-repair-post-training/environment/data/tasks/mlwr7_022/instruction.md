Compute the primary-versus-shadow prediction disagreement report from the recorded Envoy traffic.

Write `/app/out/shadow_report.json` as one JSON object with exactly these fields: `pairs` (integer), `disagreement` (object mapping each primary class to a four-decimal string), and `missing_shadow` (integer). Follow the route selection, pairing, filtering, rounding, and missing-record rules in `/app/SPEC.md`. Object key order and whitespace do not matter.

The configuration is `/app/envoy.yaml`; the newline-delimited records are `/app/access_primary.log` and `/app/access_shadow.log`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
