# Error budget ledger

Compute a ledger from Sloth event queries and counter samples. The ledger convention computes increases directly from samples rather than using Prometheus rate extrapolation. An implementation must select each series, handle resets independently, evaluate both sides of the SLI, and apply the objective with decimal arithmetic.
