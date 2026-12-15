# Instance cost attribution

A synthetic cloud usage export and training-run ledger require per-second attribution of charges, including minimum duration, interrupted spot usage, concurrency, and idle time. A solution can sweep interval boundaries with rational arithmetic and round only after accumulating each run and idle; a direct per-second implementation gives the same result.
