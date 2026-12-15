Reconcile the control plane and schema service’s versioned wire contract with the supplied producer records. Do not change the inputs.

The source workspaces are under `/app/platform`, and producer records are in `/app/platform/fixtures/records.json`. Follow `/app/PROTOCOL.md` for normalization, negotiation, and digest encoding.

Write `/app/answer.json` as one JSON object with exactly `versions`, `layouts`, and `cases`. `versions` must be the ordered array of version strings. `layouts` must map each version to its normalized wire layout. `cases` must map each record ID to its negotiation decision and, when accepted, its canonical wire digest.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
